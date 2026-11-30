"""POST /chat and POST /chat/stream (SSE of node events + results)."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, Request

from app.api import services
from app.api.context import AppContext
from app.api.deps import get_ctx
from app.api.errors import ApiError
from app.api.schemas import ChatRequest
from app.api.sse import format_sse, sse_response

router = APIRouter(tags=["chat"])


@router.post("/chat")
async def chat(body: ChatRequest, ctx: AppContext = Depends(get_ctx)):
    """Run one engine (or all three, concurrently). Answers carry inline ``[Doc · p.X · §Y]`` citations
    plus a ``citations`` list with chunk snippets, retrieved chunks and measured timings."""
    prepared = services.prepare_chat(ctx, body)
    try:
        results = await asyncio.wait_for(asyncio.to_thread(services.run_chat, ctx, prepared), ctx.chat_timeout_s)
    except asyncio.TimeoutError as exc:  # the worker thread cannot be killed; the client is released
        raise ApiError(504, "chat_timeout", f"the question took longer than {ctx.chat_timeout_s:.0f} s; try again or a single engine") from exc
    return {"query": body.query, "practice_area": body.practice_area, "results": results}


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request, ctx: AppContext = Depends(get_ctx)):
    """SSE variant: ``node`` events as each workflow node starts/finishes, then one ``result`` per engine,
    then ``done`` (or ``error``)."""
    prepared = services.prepare_chat(ctx, body)  # validation errors are normal HTTP errors
    q: queue.Queue[tuple[str, Any]] = queue.Queue()

    def worker() -> None:
        try:
            for r in services.run_chat(ctx, prepared, sink=lambda e: q.put(("node", e))):
                q.put(("result", r))
            q.put(("done", {"engines": prepared.engines}))
        except Exception as exc:  # engine failure after streaming started
            q.put(("error", {"code": "engine_failed", "message": f"{type(exc).__name__}: {str(exc)[:200]}"}))

    threading.Thread(target=worker, daemon=True).start()

    async def gen() -> AsyncIterator[str]:
        seq, deadline = 0, time.monotonic() + ctx.chat_timeout_s
        while True:
            if time.monotonic() > deadline:
                yield format_sse("error", {"code": "chat_timeout", "message": f"no result within {ctx.chat_timeout_s:.0f} s"}, seq + 1)
                return
            try:
                kind, data = await asyncio.to_thread(q.get, True, 0.25)
            except queue.Empty:
                if await request.is_disconnected():
                    return
                continue
            seq += 1
            yield format_sse(kind, data, seq)
            if kind in ("done", "error"):
                return

    return sse_response(gen())
