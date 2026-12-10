"""
api/routes.py —— HTTP 路由

接口清单
GET  /health        健康检查（Key 是否配置、向量库条数）
POST /chat          普通问答（RAG 或 Agent）
POST /chat/stream   流式问答（SSE，逐字返回）
POST /ingest        触发文档入库

SSE 事件约定
event: meta   → 来源等元信息
event: delta  → 增量文本
event: done   → 结束
event: error  → 出错
前端按 \n\n 切分事件块解析。
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.agent.react import run_agent
from app.api.dependencies import get_vector_store
from app.api.schemas import ChatRequest, ChatResponse, IngestRequest
from app.config import settings
from app.llm.client import chat, stream_chat
from app.llm.prompts import RAG_SYSTEM_PROMPT, REFUSE_ANSWER
from app.llm.schemas import RagAnswer
from app.rag.pipeline import answer_with_rag, build_context
from app.rag.retriever import retrieve

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health")
def health() -> dict:
    """健康检查：不调大模型，只做本地检查。"""
    return {
        "status": "ok",
        "api_key_configured": bool(settings.deepseek_api_key),
        "model": settings.deepseek_model,
        "embedding_provider": settings.embedding_provider,
        "documents": get_vector_store().count(),
    }


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest) -> ChatResponse:
    """普通问答。use_agent=True 走工具调用，否则走 RAG。"""
    if request.use_agent:
        result = run_agent(request.question)
        return ChatResponse(
            answer=result.answer, tool_trace=result.tool_trace, refused=False
        )
    answer = answer_with_rag(request.question)
    return ChatResponse(
        answer=answer.answer, sources=answer.sources, refused=answer.refused
    )


def _sse(event: str, data: dict) -> str:
    """把一个事件编码成 SSE 格式。注意末尾两个换行是协议要求。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """
    流式问答：先检索并发送 meta，再逐字发送 delta，最后 done。
    流式接口不能用普通 return，要返回 StreamingResponse + 生成器。
    """

    def generate():
        try:
            if request.use_agent:
                # Agent 场景下流式较复杂，退化为一次性返回（诚实说明）
                result = run_agent(request.question)
                yield _sse("meta", {"sources": [], "tool_trace": result.tool_trace})
                for i in range(0, len(result.answer), 8):
                    yield _sse("delta", {"content": result.answer[i : i + 8]})
                yield _sse("done", {"finish_reason": "stop"})
                return

            hits = retrieve(request.question)
            if not hits:
                yield _sse("meta", {"sources": [], "refused": True})
                yield _sse("delta", {"content": REFUSE_ANSWER})
                yield _sse("done", {"finish_reason": "refused"})
                return

            sources = list(dict.fromkeys(hit.source for hit in hits))
            yield _sse("meta", {"sources": sources, "refused": False})
            system_prompt = RAG_SYSTEM_PROMPT.format(context=build_context(hits))
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.question},
            ]
            for delta in stream_chat(messages):
                yield _sse("delta", {"content": delta})
            yield _sse("done", {"finish_reason": "stop"})
        except Exception as exc:  # 生成器里的异常必须自己转成 SSE 事件，否则连接直接断
            logger.exception("流式接口出错")
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    """触发文档入库。生产环境应加鉴权，这里为演示简化。"""
    from scripts.ingest import ingest_documents

    count = ingest_documents(reset=request.reset)
    return {"status": "ok", "chunks": count}

