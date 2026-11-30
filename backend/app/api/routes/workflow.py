"""GET /workflow, POST /workflow/toggle."""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, Query, Request

from app.api.context import AppContext
from app.api.deps import get_ctx
from app.api.errors import ApiError
from app.api import services
from app.api.schemas import CompareRequest, ToggleRequest
from app.api.sse import format_sse, sse_response
from app.engines.topology import ENGINE_EDGES, TOGGLEABLE_EDGES, all_edge_ids, all_node_ids, engine_topology

router = APIRouter(tags=["workflow"])


@router.get("/workflow")
def get_workflow(engine: str | None = Query(None, pattern="^(standard|hyde|graph)$"), ctx: AppContext = Depends(get_ctx)):
    """DAG definition (nodes, edges, which are toggleable, current enabled flags) per engine."""
    t = ctx.toggles
    engines = [engine] if engine else list(ENGINE_EDGES)
    return {"engines": {e: engine_topology(e, t["nodes"], t["edges"]) for e in engines},
            "toggles": {"nodes": t["nodes"], "edges": t["edges"]}}


@router.post("/workflow/toggle")
def toggle(body: ToggleRequest, ctx: AppContext = Depends(get_ctx)):
    """Enable/disable a node (passthrough when off) or a toggleable edge (data stops flowing).
    Applies to every following chat/benchmark call; a chat request can still override per call."""
    if body.reset:
        ctx.toggles["nodes"].clear()
        ctx.toggles["edges"].clear()
    elif (body.node is None) == (body.edge is None):
        raise ApiError(422, "invalid_toggle", "send exactly one of 'node', 'edge' or 'reset'")
    elif body.node is not None:
        if body.node not in all_node_ids():
            raise ApiError(404, "unknown_node", f"unknown node {body.node!r}", {"nodes": sorted(all_node_ids())})
        ctx.toggles["nodes"][body.node] = body.enabled
    else:
        if body.edge not in all_edge_ids():
            raise ApiError(404, "unknown_edge", f"unknown edge {body.edge!r}", {"edges": sorted(all_edge_ids())})
        if body.edge not in TOGGLEABLE_EDGES:
            raise ApiError(422, "edge_not_toggleable", f"edge {body.edge!r} cannot be cut; toggle its nodes instead",
                           {"toggleable": sorted(TOGGLEABLE_EDGES)})
        ctx.toggles["edges"][body.edge] = body.enabled
    return {"nodes": ctx.toggles["nodes"], "edges": ctx.toggles["edges"]}


@router.get("/eval/questions")
def gold_questions(ctx: AppContext = Depends(get_ctx)):
    """Gold questions available for scored comparisons (empty when the server has no gold set)."""
    if ctx.gold_path is None or not ctx.gold_path.exists():
        return {"available": False, "questions": []}
    from app.evaluation.gold import load_gold

    gold = load_gold(ctx.gold_path)
    return {"available": True, "questions": [{"qid": q.qid, "question": q.question, "practice_area": q.practice_area, "type": q.type,
                                              "ground_truth_answer": q.ground_truth_answer}
                                              for q in gold.questions]}


@router.post("/workflow/compare")
async def compare(body: CompareRequest, request: Request, ctx: AppContext = Depends(get_ctx)):
    """SSE: run one question with the CURRENT toggles and then with every node/edge on.

    Events: ``phase`` (which configuration is starting, with what is disabled), ``node`` (live node events tagged with
    the phase), ``result`` (answer, context chunks, timings and KPIs of that phase), then ``done`` or ``error``.
    A gold question (``qid``) adds recall and entity-relation KPIs; ``score`` adds faithfulness (extra LLM calls).
    The runs are sequential so their timings are comparable. Ablation runs are not added to the chat KPI history.
    """
    if ctx.llm is None:
        raise ApiError(503, "llm_not_configured", "No LLM is configured. Set it in .env (or start the server with --offline-llm).")
    q = gold = None
    if body.qid:
        if ctx.gold_path is None or not ctx.gold_path.exists():
            raise ApiError(404, "gold_not_found", "gold set not found on the server")
        from app.evaluation.gold import load_gold

        gold = load_gold(ctx.gold_path)
        q = next((x for x in gold.questions if x.qid == body.qid), None)
        if q is None:
            raise ApiError(404, "unknown_qid", f"no gold question {body.qid!r}")
    if not ctx.compare_lock.acquire(blocking=False):
        raise ApiError(409, "compare_running", "a comparison is already running")
    out: queue.Queue[tuple[str, Any]] = queue.Queue()

    def worker() -> None:
        try:
            services.run_compare(ctx, body, q, gold, lambda kind, data: out.put((kind, data)))
        except ApiError as exc:
            out.put(("error", {"code": exc.code, "message": exc.message}))
        except Exception as exc:  # engine/LLM failure after streaming started
            out.put(("error", {"code": "compare_failed", "message": f"{type(exc).__name__}: {str(exc)[:240]}"}))
        finally:
            ctx.compare_lock.release()
            out.put(("__end__", None))

    threading.Thread(target=worker, daemon=True).start()

    async def gen() -> AsyncIterator[str]:
        seq = 0
        while True:
            try:
                kind, data = await asyncio.to_thread(out.get, True, 0.25)
            except queue.Empty:
                if await request.is_disconnected():
                    return
                continue
            if kind == "__end__":
                return
            seq += 1
            yield format_sse(kind, data, seq)

    return sse_response(gen())
