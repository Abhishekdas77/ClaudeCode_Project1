"""GET/PUT /hyperparams."""

from __future__ import annotations

from typing import Any

import hashlib
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError

from app.api.context import AppContext, RunParams
from app.config import Hyperparams
from app.api.deps import get_ctx
from app.api.errors import ApiError
from app.api import services
from app.api.schemas import GuardrailArea, GuardrailsResponse, HyperparamsUpdate
from app.api.sse import sse_response, stream_job

router = APIRouter(tags=["config"])
HP_KEYS = ("chunk_size", "chunk_overlap", "hyde_n", "graph_hops_k", "rrf_alpha")


def hp_ranges() -> dict[str, dict[str, int | None]]:
    """Valid range of every tunable hyperparameter, read from the model's own constraints (single source of truth)."""
    out: dict[str, dict[str, int | None]] = {}
    for name in HP_KEYS:
        meta = Hyperparams.model_fields[name].metadata
        out[name] = {"min": next((m.ge for m in meta if hasattr(m, "ge")), None), "max": next((m.le for m in meta if hasattr(m, "le")), None)}
    return out


def params_payload(ctx: AppContext) -> dict[str, Any]:
    p = ctx.params
    st = ctx.index_state()
    cur = {"chunk_size": p.hyperparams.chunk_size, "chunk_overlap": p.hyperparams.chunk_overlap}
    # "unknown" (indexed before settings were recorded) is not claimed stale: the UI says it cannot tell
    stale = st["state"] == "mixed" or (st["state"] == "ok" and st["values"][0] != cur)
    return {**p.hyperparams.model_dump(), "top_k": p.top_k, "rerank_top_n": p.rerank_top_n,
            "rerank_mode": p.rerank_mode, "max_iterations": p.max_iterations,
            "min_evidence_chunks": p.min_evidence_chunks, "reindex_required": stale,
            "indexed_with": st["values"][0] if st["state"] == "ok" else None,
            "index_state": st, "defaults": Hyperparams().model_dump(), "ranges": hp_ranges()}


@router.get("/hyperparams")
def get_hyperparams(ctx: AppContext = Depends(get_ctx)):
    """Current defaults (chunk_size, chunk_overlap, hyde_n, graph_hops_k, rrf_alpha + retrieval knobs)."""
    return params_payload(ctx)


@router.put("/hyperparams")
def put_hyperparams(body: HyperparamsUpdate, ctx: AppContext = Depends(get_ctx)):
    """Partial update. Changing chunk_size/chunk_overlap flags ``reindex_required`` (existing chunks are not rewritten)."""
    upd = body.model_dump(exclude_none=True)
    try:
        hp = ctx.params.hyperparams.with_overrides({k: v for k, v in upd.items() if k in HP_KEYS})
        other = {k: v for k, v in upd.items() if k not in HP_KEYS}
        new = RunParams.model_validate({**ctx.params.model_dump(), "hyperparams": hp.model_dump(), **other})
    except ValidationError as exc:
        raise ApiError(422, "invalid_hyperparams", "invalid hyperparameter values",
                       [{"loc": [str(x) for x in e["loc"]], "message": e["msg"]} for e in exc.errors()]) from exc
    ctx.save_params(new)
    return params_payload(ctx)


@router.get("/guardrails", response_model=GuardrailsResponse)
def get_guardrails():
    """Practice-area guardrail rules exactly as injected into the system prompt (single source: ``app.prompts``)."""
    from app.prompts import GUARDRAILS

    return GuardrailsResponse(areas=[GuardrailArea(id=area.value, name=name, rules=list(rules))
                                     for area, (name, _heading, rules) in GUARDRAILS.items()])


@router.post("/reindex")
async def reindex(request: Request, ctx: AppContext = Depends(get_ctx)):
    """Rebuild the WHOLE index from the original files with the current chunk settings; SSE of the 6 pipeline steps.

    Nothing is touched unless every original file still exists. Entities/relations are re-extracted from scratch
    (no stale graph nodes), each document keeps its practice-area tag. Events: ``step`` x6, then ``done`` or ``error``.
    """
    sources = ctx.indexer.chunk_store.sources()
    if not sources:
        raise ApiError(422, "nothing_to_reindex", "the index is empty: ingest documents first")
    missing = sorted(Path(p).name for p in sources if not Path(p).is_file())
    if missing:
        raise ApiError(409, "sources_missing", "cannot re-index: some original files no longer exist (the index was not touched)",
                       {"missing": missing})
    if ctx.ingest_lock.locked():
        raise ApiError(409, "ingest_running", "an ingestion or re-index is already running")
    changed = sorted(info["filename"] or Path(p).name for p, info in sources.items()
                     if info.get("sha256") and hashlib.sha256(Path(p).read_bytes()).hexdigest() != info["sha256"])
    files = [Path(p) for p in sources]
    areas = {Path(p): (None if info["practice_area"] in (None, "unspecified") else info["practice_area"]) for p, info in sources.items()}
    job = ctx.new_job("reindex")
    job.meta = {"documents": len(files)}
    services.start_thread(lambda: services.run_ingest_job(ctx, job, files, None, rebuild=True, areas=areas,
                                                          extra={"reindexed_documents": len(files), "changed_files": changed}))
    return sse_response(stream_job(job, request))
