"""Chat API — SSE streaming with session management. SSE 流式对话实时推送思考过程"""

import json
import uuid
import logging
from typing import AsyncGenerator

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel

from config import Config
from app.dependencies import get_llm, get_retriever_tool, get_checkpointer
from app.store import create_session, get_session, update_session, get_latest_resume_file
from agent.graph import build_graph
from rag.citation import CitationExtractor

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None


def _build_graph():
    return build_graph(
        llm=get_llm(),
        retriever=get_retriever_tool(),   # 获取检索工具
        citation_extractor=CitationExtractor,
        max_retries=Config.MAX_RETRIES,
        checkpointer=get_checkpointer(),  # 获取检查点保存器，用于保存/恢复状态到 PostgreSQL
    )


# SSE 流式返回
async def _stream_response(graph, query: str, session_id: str) -> AsyncGenerator[str, None]:
    config = {"configurable": {"thread_id": session_id}}

    # 如果是新会话还没有 currentId，上传 resume 会保存成无 session_id。
    # chat 时如果当前 session 找不到，会 fallback 到全局最近 resume。
    latest_resume = await get_latest_resume_file(session_id)
    if not latest_resume:
        latest_resume = await get_latest_resume_file("")

    resume_pdf_path = latest_resume["save_path"] if latest_resume else ""

    graph_input = {
        "query": query,
        "resume_pdf_path": resume_pdf_path,
    }

    yield json.dumps({"type": "session_id", "data": session_id})  # yield懒惰生成器函数
    yield json.dumps({"type": "status", "data": "analyzing"})

    if resume_pdf_path:
        yield json.dumps({
            "type": "status",
            "data": f"using_resume:{latest_resume.get('filename')}",
        })

    try:
        final_citations = []
        final_answer = ""
        answer_buf = ""

        # 流式执行LangGraph图
        async for chunk in graph.astream(graph_input, config=config, stream_mode=["updates", "messages"]):
            stream_type, data = chunk

            if stream_type == "updates":
                for node_name, node_output in data.items():

                    # synthesize → 走 messages 流式输出
                    # chat/tool  → 走 updates 输出最终 answer
                    if node_name == "analyze":
                        sq = node_output.get("sub_queries", [])
                        if sq:
                            yield json.dumps({"type": "sub_queries", "data": sq})
                            yield json.dumps({"type": "status", "data": "searching"})

                    if node_name == "prepare_synthesis":
                        final_citations = node_output.get("citations", [])
                        logger.info(f"prepare_synthesis: {len(final_citations)} citations")

                    if (
                            node_name in ("chat", "tool")
                            and isinstance(node_output, dict)
                            and node_output.get("answer")
                    ):
                        final_answer = node_output["answer"]
                        answer_buf = final_answer
                        yield json.dumps({"type": "answer", "data": final_answer})


            # 现在只流式监听了 synthesize，所以 chat 节点虽然返回了 answer，前端也收不到
            elif stream_type == "messages":
                msg, metadata = data
                if metadata.get("langgraph_node") == "synthesize" and hasattr(msg, "content") and msg.content:
                    answer_buf += msg.content

                    yield json.dumps({"type": "answer", "data": answer_buf})

        final_answer = final_answer or answer_buf

        if not final_answer:
            yield json.dumps({"type": "answer", "data": ""})

        await graph.aupdate_state(config, {
            "messages": [
                HumanMessage(content=query),
                AIMessage(content=final_answer, additional_kwargs={"citations": final_citations}),
            ],
            "answer": final_answer,
        })

        # 最终输出
        yield json.dumps({"type": "citations", "data": final_citations})

        title_hint = query[:50] + ("…" if len(query) > 50 else "")
        session = await get_session(session_id)
        if session and not session.get("title"):
            await update_session(session_id, title=title_hint)

        # 最终输出
        yield json.dumps({"type": "done", "data": None})

    except Exception as e:
        logger.exception("Chat error")
        yield json.dumps({"type": "error", "data": str(e)})


@router.post("/chat")
async def chat(req: ChatRequest):  # FastAPI 框架会自动解析 HTTP POST 请求的 JSON body,ChatRequest 是一个 Pydantic 模型,自动将前端传来的 JSON 数据反序列化为 ChatRequest 对象
    # 接收query + session_id
    session_id = req.session_id or str(uuid.uuid4())

    if not await get_session(session_id):  # 需要访问 PostgreSQL 数据库（见 store.py）,数据库查询是 I/O 密集型操作，需要网络通信、磁盘读取。用 await 可以让出事件循环，处理其他请求，提高并发性能
        await create_session(session_id)

    graph = _build_graph()  # 每次请求都构建LangGraph智能体图，线程隔离多个用户会话（更好的做法可以缓存 graph）

    return EventSourceResponse(  # 边计算边推送数据片段
        _stream_response(graph, req.query, session_id),  # 流式输出:sub_queries(查询分解),answer(答案片段),citations(引用列表)
        media_type="text/event-stream",
    )
