"""双层图架构:

主图 (AgentState):负责查询分类、分解、综合
START → summarize (对话历史压缩上下文) → classify(问题查询分类) →
                                            ↓
                                            └── chitchat 闲聊 → 前端读取 chat.answer → END
                                            └── analyze(复杂查询分解) → [sub_agent]

子图 (SubAgentState 每个子查询独立执行，生成→动态重试反思循环):
START → retrieve → generate → reflect → DONE
                    ↑          ↓
                    └── prepare_retry → retry（质量不够好且未达最大重试次数）

主图（搜集答案，综合）
→ prepare_synthesis(准备综合) → synthesize → END
"""

from typing import Optional

from langchain_core.language_models import BaseChatModel
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Send

import logging
logger = logging.getLogger(__name__)

from .states import AgentState, SubAgentState, SubAnswer
from .nodes import (
    analyze_query,
    classify_query,
    prepare_synthesis,
    synthesize,
    summarize_conversation,
    retrieve,
    generate,
    reflect,
    chat_node_answer,
    tool_node_answer
)


# 收集子图的结果
def _collect_sub_answer(state: SubAgentState) -> dict:
    return {
        "sub_answers": [SubAnswer(
            query=state["query"],
            answer=state.get("answer", ""),
            citations=state.get("citations", []),
        )]
    }


def _build_sub_agent_graph(
    llm: BaseChatModel,
    retriever,
    citation_extractor,
    max_retries: int,
    vision_service=None,
) -> StateGraph:

    # 创建子图状态机
    sg = StateGraph(SubAgentState)

    # ————————————————nodes.py 节点包装业务逻辑———————————————————

    async def retrieve_node(state: SubAgentState) -> dict:
        return await retrieve(state, retriever=retriever, citation_extractor=citation_extractor)

    async def generate_node(state: SubAgentState) -> dict:
        return await generate(state, llm=llm, vision_service=vision_service)

    async def reflect_node(state: SubAgentState) -> dict:
        return await reflect(state, llm=llm, vision_service=vision_service)

    # ————————————————路由函数——————————————————

    # 路由函数（决定是否需要重试）
    def retry_router(state: SubAgentState) -> str:
        return should_retry(state, max_retries=max_retries)

    def should_retry(state: SubAgentState, max_retries: int = 2) -> str:
        if not state.get("is_sufficient", True) and state.get("retries", 0) < max_retries:
            logger.info(f"Reflection: insufficient, retrying ({state.get('retries', 0)}/{max_retries})")
            return "retry"  # 回到 retrieve 节点

        return "done"  # 结束子图

    def prepare_retry(state: SubAgentState) -> dict:
        retry_queries = state.get("retry_queries", [])
        query = retry_queries[0] if retry_queries else state["query"]
        return {"query": query}

    sg.add_node("retrieve", retrieve_node)
    sg.add_node("generate", generate_node)
    sg.add_node("reflect", reflect_node)
    sg.add_node("prepare_retry", prepare_retry)

    sg.add_edge(START, "retrieve")
    sg.add_edge("retrieve", "generate")
    sg.add_edge("generate", "reflect")
    # 条件边,根据反思结果决定结束还是重新思考
    sg.add_conditional_edges("reflect", retry_router, {
        "retry": "prepare_retry",
        "done": END,
    })
    sg.add_edge("prepare_retry", "retrieve")  # 重试边

    return sg


def build_graph(
    llm: BaseChatModel,
    retriever,
    citation_extractor,
    max_retries: int = 2,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    vision_service=None,
):

    # 为每个子查询编译建独立的子图。但每次调用都重新编译子图（性能问题，可以优化为缓存）
    async def sub_agent_node(state: dict) -> dict:
        sub_graph = _build_sub_agent_graph(llm, retriever, citation_extractor, max_retries, vision_service).compile()
        sub_input = {
            "query": state["query"],
            "query_type": state.get("query_type", "general"),
            "documents": [],
            "answer": "",
            "citations": [],
            "is_sufficient": False,
            "retry_queries": [],
            "retries": 0,
            "needs_vlm": False,
        }

        # 执行子图并返回
        result = await sub_graph.ainvoke(sub_input)
        return _collect_sub_answer(result)

    # ————————————————nodes.py 节点包装———————————————————

    # 对话历史压缩
    async def summarize_node(state: AgentState) -> dict:
        return await summarize_conversation(state, llm=llm)

    # 查询分类 classify_node 执行完成后
    async def classify_node(state: AgentState) -> dict:
        result = await classify_query(state, llm=llm)
        query_type = result["query_type"]

        # 如果是 chitchat，标记状态
        state["is_chitchat"] = query_type == "chitchat"

        return result

    # 查询分解
    async def analyze_node(state: AgentState) -> dict:
        return await analyze_query(state, llm=llm)

    # 答案综合
    async def synthesize_node(state: AgentState) -> dict:
        return await synthesize(state, llm=llm)

    # 闲聊直接回答
    async def chat_node(state: AgentState) -> dict:
        result = await chat_node_answer(state, llm=llm)
        logger.info(f"[CHAT NODE RETURN] {result}")
        return result

    # 工具节点
    async def tool_node(state: AgentState) -> dict:
        result = await tool_node_answer(state, llm=llm)
        logger.info(f"[TOOL NODE RETURN] {result}")
        return result

    # ————————————————路由函数——————————————————

    # 调度器分发函数，将分解后的多个子查询并行分发到多个子agent（Send 是 LangGraph 的特殊类型，用于启动子图）
    def dispatch(state: AgentState):
        return [Send("sub_agent", {"query": q, "query_type": state.get("query_type", "general")}) for q in state["sub_queries"]]

    # 根据分类结果决定是闲聊还是rag，还是调用tool
    def route_after_classify(state: AgentState) -> str:
        query_type = state.get("query_type")

        if query_type == "chitchat":
            return "chat"

        if query_type == "tool":
            return "tool"

        return "rag"

    # ————————————————构建图——————————————————

    graph = StateGraph(AgentState)   # 创建主图状态机

    graph.add_node("summarize", summarize_node)
    graph.add_node("classify", classify_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("sub_agent", sub_agent_node)
    graph.add_node("prepare_synthesis", prepare_synthesis)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("chat", chat_node)
    graph.add_node("tool", tool_node)

    graph.add_edge(START, "summarize")
    graph.add_edge("summarize", "classify")

    graph.add_conditional_edges("classify", route_after_classify, {
        "chat": "chat",
        "tool": "tool",
        "rag": "analyze",
    })

    # 条件便动态分发（并行执行多个子 agent）
    graph.add_conditional_edges("analyze", dispatch, ["sub_agent"])

    graph.add_edge("sub_agent", "prepare_synthesis")
    graph.add_edge("prepare_synthesis", "synthesize")

    graph.add_edge("synthesize", END)
    graph.add_edge("chat", END)
    graph.add_edge("tool", END)

    # 编译图（绑定检查点保存器）
    return graph.compile(checkpointer=checkpointer)
