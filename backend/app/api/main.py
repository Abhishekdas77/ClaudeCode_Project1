"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.context import AppContext
from app.api.errors import install_error_handlers
from app.api.routes import benchmark, chat, config, graph, ingest, telemetry, workflow

log = logging.getLogger("api")
VERSION = "0.1.0"


def create_app(ctx: AppContext) -> FastAPI:
    """Build the app around an :class:`AppContext` (fakes in tests, real components in production)."""
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        ctx.close()

    app = FastAPI(title="multi-rag-benchmark API", version=VERSION, lifespan=lifespan)
    app.state.ctx = ctx

    app.add_middleware(CORSMiddleware, allow_origins=ctx.cors_origins, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Request-ID"], allow_credentials=False)

    @app.middleware("http")
    async def request_log(request: Request, call_next):  # noqa: ANN001
        """Request logging: method, path (no query string, no body), status, duration, request id."""
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            log.info("request method=%s path=%s status=%s duration_ms=%.1f request_id=%s", request.method,
                     request.url.path, status, (time.perf_counter() - t0) * 1000, request.state.request_id)

    install_error_handlers(app)
    for module in (ingest, graph, chat, workflow, config, telemetry, benchmark):
        app.include_router(module.router, prefix="/api")

    @app.get("/api/health", tags=["health"])
    def health():
        idx = ctx.indexer
        gs = idx.graph.stats()
        return {"status": "ok", "version": VERSION, "llm_configured": ctx.llm is not None, "offline_llm": ctx.offline,
                "reranker": type(ctx.reranker).__name__ if ctx.reranker else None,
                "index": {"chunks": len(idx.chunk_store), "vectors": len(idx.vectors),
                          "entities": gs["nodes"], "relations": gs["edges"]}}

    return app
