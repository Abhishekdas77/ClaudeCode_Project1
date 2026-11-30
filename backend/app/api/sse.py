"""Server-Sent Events helpers."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

from fastapi import Request
from fastapi.responses import StreamingResponse

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


def format_sse(event: str, data: Any, event_id: int | None = None) -> str:
    """One SSE frame."""
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def sse_response(gen: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(gen, media_type="text/event-stream", headers=SSE_HEADERS)


async def stream_job(job: Any, request: Request, poll_s: float = 0.05) -> AsyncIterator[str]:
    """Replay a job's events from the start, then follow it live until it finishes."""
    i = 0
    while True:
        events = job.snapshot_events()
        while i < len(events):
            e = events[i]
            yield format_sse(e["type"], e["data"], e["seq"])
            i += 1
        if job.finished and i >= len(job.snapshot_events()):
            return
        if await request.is_disconnected():
            return
        await asyncio.sleep(poll_s)
