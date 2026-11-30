"""FastAPI dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Request

from app.api.context import AppContext


def get_ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def result_files(ctx: AppContext) -> list[Path]:
    """Benchmark result files, newest first."""
    if not ctx.results_dir.exists():
        return []
    return sorted(ctx.results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def read_result(path: Path, detail: bool) -> dict[str, Any]:
    """Load a result file; drop the bulky per-question ``detail`` unless requested."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not detail:
        for row in data.get("results", []):
            row.pop("detail", None)
    return data
