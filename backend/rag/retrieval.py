"""Retrieval module: hybrid search + rerank + parent-child recall + optional HyDE.

混合检索引擎

query → 缓存检查 (Retrieval Cache)，加速重复查询

      → HyDE Hypothetical Document Embeddings 查询扩展LLM（可选） LLM生成假设文档
      → 构建过滤表达式  章节/节点类型路由

      → （召回阶段）BM25（Best Matching 稀疏检索，精确快速关键词匹配） + Dense（稠密检索，语义相似度，COSINE 余弦夹角相似度 阵乘法） = 混合搜索（粗排，召回 40 个候选）
      → RRF Reciprocal Rank Fusion 融合两者优势，合并"稀疏+稠密"的结果，拿到综合排名

      → （精排阶段）CrossEncoder BGE Reranker重排序（精排，到 20 个）答案质量显著提高（40次 Transformer 前向传播，较Dense慢）
      → 父子扩展。原始段落切分，子块集合用于检索，父块集合用于召回（子块太短，缺乏上下文；父块包含完整上下文信息，利于 LLM 理解）

      → 按 chunk_id 去重
      → 返回 Top-K (默认5个) 给 LLM 生成答案
      → 写入缓存，加速下次查询

"""

import logging
from typing import Optional
from langchain_core.documents import Document
from langchain_milvus import Milvus
from .cache import RetrievalCache
from .factory import EmbeddingService, RerankerService, MilvusStoreFactory

logger = logging.getLogger(__name__)

RERANK_FETCH_MULTIPLIER = 2
DEDUP_FETCH_MULTIPLIER = 2


class Retriever:
    """Hybrid retriever with BM25+dense fusion, reranking, and parent-child recall."""

    # 初始化与依赖注入
    def __init__(
        self,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        milvus_uri: str = "http://localhost:19530",
        collection_name: str = "papers",
        llm: Optional[object] = None,
        enable_cache: bool = True,
        child_store: Optional[Milvus] = None,
        parent_store: Optional[Milvus] = None,
    ):
        # === 单例模式获取模型 ===
        self.embeddings = EmbeddingService.get_embeddings(embedding_model)
        self.reranker = RerankerService.get_reranker(reranker_model)
        self.milvus_uri = milvus_uri
        self.collection_name = collection_name
        self.llm = llm

        # === 检索缓存 ===
        self.cache = RetrievalCache(self.embeddings) if enable_cache else None

        # === 创建父子向量库 ===
        self._child_store = child_store or MilvusStoreFactory.create_store(
            self.embeddings, milvus_uri, collection_name, is_child=True
        )
        self._parent_store = parent_store or MilvusStoreFactory.create_store(
            self.embeddings, milvus_uri, collection_name, is_child=False
        )

    def retrieve(
        self,
        query: str,
        k: int = 5,
        use_hyde: bool = False,
        rerank: bool = True,
        expand_parent: bool = True,
        rrf_k: int = 60,
        fetch_k: int = 20,
        node_type_filter: Optional[list[str]] = None,
        section_type_filter: Optional[list[str]] = None,
    ) -> list[Document]:

        if self._child_store.col is None:
            logger.warning("Collection not found, no documents indexed yet.")
            return []

        # 1. 检查缓存
        if self.cache:
            cached = self.cache.get(query)
            if cached is not None:
                logger.debug(f"Cache hit for query: {query[:50]}...")
                return cached  # 直接返回缓存结果，显著提升性能（特别是热门问题）

        # 2. HyDE 查询扩展（可选）
        search_query = self._hyde(query) if use_hyde and self.llm else query

        # 3. 构建 Milvus 过滤表达式
        expr = self._build_expr(node_type_filter, section_type_filter)

        # 4. 混合搜索 + 重排序
        if rerank and self.reranker:

            # 召回阶段：混合检索获取 40 个候选文档（fetch_k * 2 = 20 * 2）=
            children = self._hybrid_search(self._child_store, search_query, fetch_k * RERANK_FETCH_MULTIPLIER, rrf_k, expr)
            if not children:
                logger.warning(f"No results found for query: {query[:50]}...")
                return []

            #  CrossEncoder 重排序阶段：筛选出最相关的 20 个
            children = self._rerank(query, children, fetch_k)
        else:
            # 如果不使用重排序，直接返回 20 个
            children = self._hybrid_search(self._child_store, search_query, fetch_k, rrf_k, expr)
            if not children:
                logger.warning(f"No results found for query: {query[:50]}...")
                return []

        # 扩展到父块
        if expand_parent:
            results = self._expand_to_parents(children[:k * DEDUP_FETCH_MULTIPLIER])
        else:
            results = children[:k * DEDUP_FETCH_MULTIPLIER]

        seen = set()

        # 按照 chunk_id 去重。防止同一文档多次出现、保证结果多样性、控制最终输出数量
        deduped = []
        for doc in results:
            cid = doc.metadata.get("chunk_id", id(doc))
            if cid not in seen:
                seen.add(cid)
                deduped.append(doc)

        # 返回 Top-5
        final = deduped[:k]  # k=5

        # 写入缓存。使用查询的向量嵌入作为键，相似度阈值判断是否命中，加速重复或相似查询
        if self.cache:
            self.cache.put(query, final)
        
        logger.info(f"Retrieved {len(final)} results for query: {query[:50]}...")
        return final



    """
    用户查询: "量子比特的退相干时间是多少？"
        ↓
    向量空间中的查询向量可能不够准确
        ↓
     (假设文档与真实文档在向量空间中更接近，LLM 已经"知道"答案的大致形式，适合复杂、专业的学术问题)
    LLM 生成假设文档:
    "量子比特的退相干时间通常在微秒到毫秒级别。
    超导量子比特的退相干时间约为100微秒，
    而离子阱量子比特可以达到数毫秒..."
        ↓
    用假设文档的向量进行检索，更准确地匹配相关文档
    """
    def _hyde(self, query: str) -> str:

        # 请从一篇学术论文中选择一篇短文来回答以下问题。不要解释，只写文章。
        prompt = (
            "Please write a short passage from an academic paper that would answer "
            f"the following question. Do not explain, just write the passage.\n\n"
            f"Question: {query}\n\nPassage:"
        )
        try:
            response = self.llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            return content.strip()
        except Exception:
            return query # 失败时降级为原始查询


    def _build_expr(self, node_type_filter: Optional[list[str]], section_type_filter: Optional[list[str]]) -> Optional[str]:
        """构建 Milvus 过滤表达式。在数据库层面过滤，减少检索范围。"""
        parts = []
        if node_type_filter:
            types = " || ".join(f'node_type == "{t}"' for t in node_type_filter)
            parts.append(f"({types})")
        if section_type_filter:
            types = " || ".join(f'section_type == "{t}"' for t in section_type_filter)
            parts.append(f"({types})")
        return " && ".join(parts) if parts else None


    """
    查询: "量子计算原理"
        ↓
    │ BM25 稀疏检索                         │
    │ - 基于关键词匹配                       │
    │ - 找到包含"量子"、"计算"的文档         │
    │ - 返回 Top-40 + COSINE 分数                  │
        ↓
    │ Dense 稠密检索                        │
    │ - 基于向量相似度                       │
    │ - 语义相关的文档                       │
    │ - 返回 Top-40 + BM25 分数                  │
        ↓
    │ Milvus 内部 RRF (Reciprocal Rank Fusion) 倒秩融合    │
    │ - 合并两个列表，使用 RRF 公式计算综合分数 │
    │ - 公式: score = Σ 1/(k + rank_i)     │
    │ - k=60 (rrf_k 参数)                  │
    │ - 返回最终的 Top-K                    │
    
    
    # 假设 BM25 和 Dense 的结果
    bm25_results = [
        (doc_A, rank=1),  # doc_A BM25 排名第1
        (doc_B, rank=2),
        (doc_C, rank=3),
    ]
    
    dense_results = [
        (doc_B, rank=1),
        (doc_D, rank=2),
        (doc_A, rank=3),  # doc_A Dense 排名第3
    ]
    
    # RRF 评分 (k=60)
    doc_A: 1/(60+1) + 1/(60+3) = 0.0164 + 0.0159 = 0.0323 > doc_A > doc_D > doc_C
    doc_B: 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325  ← doc_B 最高分
    doc_C: 1/(60+3) = 0.0159
    doc_D: 1/(60+2) = 0.0161

    返回融合后的 Top-40 文档
    """

    # 实现混合搜索
    def _hybrid_search(
            self, store: Milvus, query: str, k: int, rrf_k: int, expr: Optional[str] = None
    ) -> list[Document]:
        kwargs = {"k": k}
        if expr:
            kwargs["expr"] = expr

        return store.similarity_search(query, **kwargs)  # 调用 factory.py 中底层 langchain_milvus 库实现混检

    """
    输入: 40个候选文档
        ↓
    CrossEncoder 逐一评估:
    ├─ (query, doc_1) → 0.92
    ├─ (query, doc_2) → 0.85
    ├─ (query, doc_3) → 0.78
    └─ ... (共40次)
        ↓
    排序并截取 Top-20，输出 20个高质量文档
    """
    def _rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        if not docs:
            return docs

        # === 构建 (query, document) 配对 ===
        pairs = [(query, doc.page_content) for doc in docs]

        # === CrossEncoder 批量打分推理（GPU）。输出示例: [0.92, 0.85, 0.78, 0.45, ...]

        # reranker 在 factory.py 中获取到 CrossEncoder
        # reranker.predict 底层 sentence_transformers 库，输入配对列表交叉注意，Tokenization，自注意力前向传播，输出 score 列表
        scores = self.reranker.predict(pairs)

        # === 按分数降序排序 ===
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

        # === 返回 Top-K ===
        return [doc for doc, _ in ranked[:top_k]]

    """
    检索到的子块:
    ├─ child_001 (parent_id: parent_A)  ← 同一个父块
    ├─ child_002 (parent_id: parent_A)  ← 同一个父块
    ├─ child_003 (parent_id: parent_B)
    └─ child_004 (parent_id: parent_C)
    
    去重后的父块 ID:
    [parent_A, parent_B, parent_C]
    
    从父块存储中检索:
    ├─ parent_A (完整段落，500 tokens)
    ├─ parent_B (完整段落，600 tokens)
    └─ parent_C (完整段落, 450 tokens)
    
    返回这3个父块给 LLM
    

    父子分块策略（Parent-Child Chunking）：
    
    父块 (大片段，保留上下文):
    ├─ chunk_id: "parent_001"
    └─ 内容: 完整的段落 (500-1000 tokens)
    
    子块 (小片段，精准匹配):
    
    ├─ chunk_id: "child_001", parent_id: "parent_001"
    │   └─ 内容: "量子计算利用量子力学原理" (100-200 tokens)
    ├─ chunk_id: "child_002", parent_id: "parent_001"
    │   └─ 内容: "量子比特是基本信息单位" (100-200 tokens)
    └─ chunk_id: "child_003", parent_id: "parent_001"
        └─ 内容: "量子纠缠实现并行计算" (100-200 tokens)  # 通过 parent_id 找到 parent_001 返回完整的父块给 LLM


    """
    # 扩展到父块，父块包含完整信息，利于 LLM 理解（子块太短，缺乏上下文；父块包含完整信息，利于 LLM 理解）

    # 输入检索到的子块列表
    def _expand_to_parents(self, children: list[Document]) -> list[Document]:

        # === 提取唯一的父块 ID（去重后） ===

        # dict.fromkeys() 创建一个字典，将重复的键值对去掉，且保持顺序。普通 set 去重不保证顺序
        parent_ids = list(dict.fromkeys(
            doc.metadata.get("chunk_parent_id")
            for doc in children
            if doc.metadata.get("chunk_parent_id")
        ))

        if not parent_ids:
            return children

        # === 从父块存储中检索完整文档 ===
        parents = []
        for pid in parent_ids:
            try:
                expr = f'chunk_id == "{pid}"'

                # 用 "dummy" 查询父向量库，是因为通过 expr 精确匹配 ID，而不是通过相似度搜索
                hits = self._parent_store.similarity_search("dummy", k=1, expr=expr)
                parents.extend(hits)
            except Exception as e:
                logger.error(f"Failed to fetch parent {pid}: {e}")

        return parents if parents else children


    def get_updater(self):
        """获取此 存储的IncrementalUpdater。"""
        from .incremental import IncrementalUpdater
        return IncrementalUpdater(self._parent_store, self._child_store)

