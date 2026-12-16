"""Chat (sync + SSE streaming) and side-by-side Naive vs Advanced Compare endpoints."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from backend.app.schemas.chat import ChatRequest, ChatResponse, CompareRequest, CompareResponse

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _sse_frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("", response_model=ChatResponse)
async def chat_sync(request: Request, body: ChatRequest) -> ChatResponse:
    container = request.app.state.container
    return await container.advanced_rag.run(body)


@router.post("/stream")
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    container = request.app.state.container

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event_name, payload in container.advanced_rag.stream(body):
                yield _sse_frame(event_name, payload)
        except Exception as exc:
            yield _sse_frame("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/compare", response_model=CompareResponse)
async def compare_naive_vs_advanced(request: Request, body: CompareRequest) -> CompareResponse:
    container = request.app.state.container
    adv_req = ChatRequest(query=body.query, use_cache=body.use_cache)
    naive_res, adv_res = await asyncio.gather(
        container.naive_rag.run(body.query),
        container.advanced_rag.run(adv_req),
    )
    return CompareResponse(query=body.query, naive=naive_res, advanced=adv_res)
