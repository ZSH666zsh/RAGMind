"""Node functions for the multi-agent RAG graph. 智能体节点逻辑"""

import re
import logging

from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, AIMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.documents import Document

from .states import AgentState, SubAgentState
from .prompts import QUERY_ANALYZER, QUERY_CLASSIFIER, SYNTHESIZER, GENERATOR, REFLECTOR, SUMMARIZER, CHAT_PROMPT

logger = logging.getLogger(__name__)

WINDOW_SIZE = 6


class QueryClassification(BaseModel):
    query_type: str = Field(
        description="One of: experimental_result, method, background, general, chitchat, tool")

class QueryAnalysis(BaseModel):
    sub_queries: list[str] = Field(description="List of sub-queries, original query first")

class ReflectionResult(BaseModel):
    is_sufficient: bool = Field(description="Whether the answer is sufficient")
    retry_queries: list[str] = Field(default_factory=list, description="Queries for missing info")


def _build_context_header(state: AgentState) -> str:
    parts = []
    summary = state.get("summary", "")
    if summary:
        parts.append(f"<conversation_summary>\n{summary}\n</conversation_summary>")

    recent = state.get("messages", [])[-WINDOW_SIZE:]
    if recent:
        lines = []
        for msg in recent:
            if isinstance(msg, HumanMessage):
                role = "User"
            elif isinstance(msg, AIMessage):
                role = "Assistant"
            else:
                continue
            lines.append(f"{role}: {msg.content}")
        if lines:
            parts.append("<recent_conversation>\n" + "\n".join(lines) + "\n</recent_conversation>")

    return "\n\n".join(parts)


def _remap_citations(answer: str, offset: int) -> str:
    def _replace(m):
        return f"[{int(m.group(1)) + offset}]"
    return re.sub(r"\[(\d+)\]", _replace, answer)



"""主图节点:"""

# summarize_conversation: 对话历史压缩（窗口大小=6）
# 多轮对话后 tokens 可能超出 LLM 上下文窗口，压缩历史摘要 (100 tokens) 替代前3轮，和最近6条消息 (300 tokens)
async def summarize_conversation(state: AgentState, llm: BaseChatModel) -> dict:
    messages = state.get("messages", [])
    existing_summary = state.get("summary", "")

    # 如果消息数 <= 6，不压缩
    if len(messages) <= WINDOW_SIZE:
        return {}

    # 总结旧消息，保留最近6条
    to_summarize = messages[:-WINDOW_SIZE]

    lines = []
    if existing_summary:
        lines.append(f"Previous summary: {existing_summary}")

    for msg in to_summarize:
        if isinstance(msg, HumanMessage):
            role = "User"
        elif isinstance(msg, AIMessage):
            role = "Assistant"
        else:
            continue
        lines.append(f"{role}: {msg.content}")

    if not lines:
        return {}

    history = "\n".join(lines)

    # 调用 LLM 生成摘要
    resp = await llm.ainvoke([
        SystemMessage(content=SUMMARIZER.format(history=history)),
        HumanMessage(content="Summarize the above conversation."),
    ])

    # 返回新摘要
    return {
        "summary": resp.content,
        "messages": [RemoveMessage(id=m.id) for m in to_summarize],
    }


# classify_query: 查询分类
async def classify_query(state: AgentState, llm: BaseChatModel) -> dict:
    from .tools import set_query_type
    query = state["query"]

    # === 结构化分类 ===
    structured_llm = llm.with_structured_output(QueryClassification)
    try:
        result: QueryClassification = await structured_llm.ainvoke([
            SystemMessage(content=QUERY_CLASSIFIER),  # 系统提示词，五种问题分类标准（experimental_result/method/background/general）
            HumanMessage(content=query),
        ])
        query_type = result.query_type

        # 验证分类结果
        if query_type not in (
                "experimental_result",
                "method",
                "background",
                "general",
                "chitchat",

                "tool",
        ):
            query_type = "chitchat"
    except Exception:
        query_type = "general"  # 默认分类

    # 保存到 ContextVar（线程局部变量）
    set_query_type(query_type)
    logger.info(f"Query classified as: {query_type}")
    return {"query_type": query_type}


# analyze_query: 结构化输出子查询列表
"""
用户问："量子计算的原理和应用有什么区别？"

sub_queries=[
        "量子计算的原理是什么？",
        "量子计算有哪些应用？",
        "量子计算原理和应用的区别"
    ]
"""
async def analyze_query(state: AgentState, llm: BaseChatModel) -> dict:
    query = state["query"]
    context_header = _build_context_header(state)  # 构建对话上下文，包含对话历史，避免重复提问

    system_content = QUERY_ANALYZER  # 系统提示词，问题分析拆解师
    if context_header:
        system_content += f"\n\n# Conversation Context\n{context_header}"
    msgs = [SystemMessage(content=system_content), HumanMessage(content=query)]

    # === 结构化输出，强制 LLM 返回符合 QueryAnalysis 格式的 JSON ===
    structured_llm = llm.with_structured_output(QueryAnalysis)
    try:
        result: QueryAnalysis = await structured_llm.ainvoke(msgs)
        sub_queries = result.sub_queries
    except Exception:
        sub_queries = [query]  # 失败时降级为原始单查询

    # 确保原始查询在列表中
    if query not in sub_queries:
        sub_queries.insert(0, query)

    logger.info(f"Decomposed into {len(sub_queries)} sub-queries")
    return {"sub_queries": sub_queries}


def prepare_synthesis(state: AgentState) -> dict:
    sub_answers = state.get("sub_answers", [])
    context_header = _build_context_header(state)

    # 整合所有子答案
    context_parts = []
    all_citations = []
    global_idx = 0

    for sa in sub_answers:
        # 重映射引用编号
        remapped = _remap_citations(sa["answer"], global_idx)
        context_parts.append(f"Q: {sa['query']}\nA: {remapped}")
        sa_citations = sa.get("citations", [])

        # 全局引用列表
        all_citations.extend(sa_citations)
        global_idx += max(len(sa_citations), 1)

    sub_context = "\n\n".join(context_parts)

    # 格式化合成器提示词，综合多源发现师
    system_content = SYNTHESIZER.format(context=sub_context)
    if context_header:
        system_content += f"\n\n# Conversation Context\n{context_header}"

    return {
        "synth_messages": [
            SystemMessage(content=system_content),
            HumanMessage(content=f"原始问题：{state['query']}"),
        ],
        "citations": all_citations,
    }



# synthesize: 流式合成最终答案
async def synthesize(state: AgentState, llm: BaseChatModel) -> dict:
    synth_messages = state.get("synth_messages", [])
    if not synth_messages:
        return {"answer": ""}
    chunks = []

    # === 流式生成 ===
    async for chunk in llm.astream(synth_messages):
        if chunk.content:
            chunks.append(chunk.content)
    return {"answer": "".join(chunks)}


# chat_node 日常对话，直接基于对话历史回答
async def chat_node_answer(state: AgentState, llm: BaseChatModel) -> dict:
    query = state["query"]
    context_header = _build_context_header(state)  # 构建上下文

    system_content = CHAT_PROMPT
    if context_header:
        system_content += f"\n\n# Conversation Context\n{context_header}"

    # 调用 LLM
    resp = await llm.ainvoke([
        SystemMessage(content=system_content),
        HumanMessage(content=query),
    ])
    return {"answer": resp.content}

# 工具节点
async def tool_node_answer(state: AgentState, llm: BaseChatModel) -> dict:
    from .tool_system import select_tool, execute_tool, tool_answer

    query = state["query"]

    tool_context = {
        "resume_pdf_path": state.get("resume_pdf_path", ""),
    }

    decision = await select_tool(query, llm, context=tool_context)

    if decision.tool_name == "none":
        return {
            "answer": "这个问题需要外部实时信息或工具能力，但当前系统没有合适的工具处理。"
        }

    tool_result = await execute_tool(decision.tool_name, decision.args)

    answer = await tool_answer(
        query=query,
        tool_name=decision.tool_name,
        tool_result=tool_result,
        llm=llm,
    )

    return {
        "answer": answer,
        "tool_name": decision.tool_name,
        "tool_result": tool_result,
    }

"""

子图节点 1 retrieve:
    并发检索多个查询
    按查询类型路由到特定章节（实验/方法/背景）
    VLM 需求判断
"""

# --------------- Sub-agent nodes ---------------

async def retrieve(state: SubAgentState, retriever, citation_extractor) -> dict:
    from rag.factory import is_visual_query
    import asyncio

    query = state["query"]
    retry_queries = state.get("retry_queries", [])
    query_type = state.get("query_type", "general")


    # 定检索哪些查询，重试时并发使用所有重试查询；否则就是主查询
    queries = retry_queries if retry_queries else [query]

    # === 章节路由配置 ===
    _ROUTE_CONFIG: dict[str, list[str] | None] = {
        "experimental_result": ["experiment"],  # 只检索论文的实验章节
        "method": ["method"],  # 只检索论文的方法章节
        "background": ["background"],
        "general": None,  # 检索全部
    }

    # 根据查询类型路由到特定章节
    section_type_filter = _ROUTE_CONFIG.get(query_type)

    # === 单个查询的检索函数 ===
    def _invoke(q: str) -> list[Document]:
        # 并发检索
        docs = retriever.invoke(q, section_type_filter=section_type_filter)

        # 如果没找到且有限制，放宽限制重新检索
        if not docs and section_type_filter:
            docs = retriever.invoke(q, section_type_filter=None)
        return docs

    # 发检索多个查询
    loop = asyncio.get_event_loop()
    results = await asyncio.gather(*[
        loop.run_in_executor(None, _invoke, q) for q in queries
    ])

    # 按 chunk_id 去重
    seen_ids: set[str] = set()
    docs: list[Document] = []
    for batch in results:
        for doc in batch:
            cid = doc.metadata.get("chunk_id", id(doc))
            if cid not in seen_ids:
                seen_ids.add(cid)
                docs.append(doc)

    # 提取引用信息
    citations = citation_extractor.extract_all(docs) if docs else []
    documents = []
    for doc, cite in zip(docs, citations):
        source = citation_extractor.format_citation(cite)
        documents.append(f"{doc.page_content}\n[Source: {source}]")

    if len(docs) != len(citations):
        logger.warning(f"Doc/citation count mismatch: {len(docs)} docs vs {len(citations)} citations")

    # 判断是否需要 VLM
    has_figure = any(
        c.get("node_type") == "figure" and c.get("metadata", {}).get("image_path")
        for c in citations
    )
    needs_vlm = is_visual_query(query) and has_figure

    truncated = query[:50] + ("..." if len(query) > 50 else "")
    logger.info(f"Retrieved {len(documents)} docs for: {truncated} (queries={len(queries)}) | needs_vlm={needs_vlm}")
    return {
        "documents": documents,
        "citations": citations,
        "needs_vlm": needs_vlm
    }


"""
子图节点 2 generate:
    基于上下文生成答案
    可选注入 VLM 图表分析
"""
async def generate(state: SubAgentState, llm: BaseChatModel, vision_service=None) -> dict:
    query = state["query"]
    documents = state.get("documents", [])
    citations = state.get("citations", [])
    needs_vlm = state.get("needs_vlm", False)

    # 如果需要 VLM，注入图表分析，generate → 调用 VLM 分析图片返回："图2显示准确率随训练轮数增加而提升..."，加入上下文
    if needs_vlm and vision_service:
        from rag.factory import should_invoke_vlm
        has_figure = any(
            c.get("node_type") == "figure" and c.get("metadata", {}).get("image_path")
            for c in citations
        )
        if should_invoke_vlm(query, has_figure):
            for cite in citations:
                if cite.get("node_type") != "figure":
                    continue
                image_path = cite.get("metadata", {}).get("image_path")
                if not image_path:
                    continue

                # 获取或生成 VLM 描述
                vlm_desc = cite.get("metadata", {}).get("vlm_description")
                if not vlm_desc:
                    caption = cite.get("text", "")
                    vlm_desc = vision_service.analyze_figure(image_path, caption)
                    if vlm_desc:
                        cite.setdefault("metadata", {})["vlm_description"] = vlm_desc

                # 注入到文档列表
                if vlm_desc:
                    documents = list(documents) + [f"[Figure Analysis] {vlm_desc}"]
                    logger.info(f"VLM analysis injected for figure: {image_path}")

    if not documents:
        return {
            "answer": "抱歉，我在上传的论文中没有找到与这个问题相关的信息。"
        }

    context = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(documents, 1))

    # 调用 LLM 生成
    resp = await llm.ainvoke([
        SystemMessage(content=GENERATOR),  # 基于证据的精准问答师
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ])

    # 增加了 Strict-RAG 机制：无检索结果拒答、无引用拒答、只允许基于知识库证据生成答案。
    answer = resp.content
    if not re.search(r"\[\d+\]", answer):
        return {
            "answer": "抱歉，知识库中没有足够证据支持回答这个问题。"
        }

    return {"answer": answer}


"""
子图节点 3 reflect:
    评估答案充分性
    生成重试查询
    VLM fallback 机制
"""
async def reflect(state: SubAgentState, llm: BaseChatModel, vision_service=None) -> dict:
    query = state["query"]
    answer = state.get("answer", "")
    documents = state.get("documents", [])
    citations = state.get("citations", [])
    retries = state.get("retries", 0)

    if not documents:
        return {"is_sufficient": True, "retry_queries": [], "retries": retries + 1}

    # 结构化输出评估结果
    structured_llm = llm.with_structured_output(ReflectionResult)
    try:
        result: ReflectionResult = await structured_llm.ainvoke([
            SystemMessage(content=REFLECTOR),
            HumanMessage(content=f"Question: {query}\nAnswer: {answer}"),
        ])
        is_sufficient = result.is_sufficient
        retry_queries = result.retry_queries
    except Exception:
        is_sufficient = True
        retry_queries = []

    # VLM fallback: 如果答案不足且有图表，触发 VLM 分析并调用 LLM 重新生成
    if not is_sufficient and vision_service and not state.get("needs_vlm", False):
        from rag.factory import should_invoke_vlm
        figure_citations = [
            c for c in citations
            if c.get("node_type") == "figure" and c.get("metadata", {}).get("image_path")
        ]
        has_figure = bool(figure_citations)
        if should_invoke_vlm(query, has_figure, answer=answer):
            # 最多分析2个图表（控制成本）
            extra_docs = []
            for cite in figure_citations[:2]:  # cap at 2 to control cost
                image_path = cite["metadata"]["image_path"]
                vlm_desc = cite["metadata"].get("vlm_description")
                if not vlm_desc:
                    caption = cite.get("text", "")
                    vlm_desc = vision_service.analyze_figure(image_path, caption)
                    if vlm_desc:
                        cite["metadata"]["vlm_description"] = vlm_desc
                if vlm_desc:
                    extra_docs.append(f"[Figure Analysis] {vlm_desc}")
                    logger.info(f"VLM fallback triggered for: {image_path}")

            # 用增强的文档重新生成答案
            if extra_docs:
                enhanced_docs = list(documents) + extra_docs
                context = "\n\n".join(f"[{i}] {d}" for i, d in enumerate(enhanced_docs, 1))
                resp = await llm.ainvoke([
                    SystemMessage(content=GENERATOR),
                    HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
                ])

                # 直接返回增强后的答案（跳过重试循环）
                return {
                    "answer": resp.content,
                    "documents": enhanced_docs,
                    "needs_vlm": True,   # mark as used to prevent re-trigger
                    "is_sufficient": True,
                    "retry_queries": [],
                    "retries": retries + 1,
                }

    return {
        "is_sufficient": is_sufficient,
        "retry_queries": retry_queries,
        "retries": retries + 1,
    }
