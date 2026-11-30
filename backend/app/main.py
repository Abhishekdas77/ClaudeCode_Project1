"""ASGI entry point: ``uvicorn app.main:app --reload --port 8000`` (run from ``backend/``).

Equivalent to ``python -m app.cli serve``. Configuration comes from ``.env`` and these env vars:
``API_INDEX_DIR``, ``API_OFFLINE_LLM=1`` (no key needed), ``API_RERANK`` (cross_encoder|none),
``API_EXTRACTOR`` (auto|llm|heuristic).
"""

from __future__ import annotations

from app.api.server import create_default_app

app = create_default_app()
