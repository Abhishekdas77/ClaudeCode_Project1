"""GET /kpis - live aggregates from run history (+ the latest benchmark's quality KPIs)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.context import AppContext
from app.api.deps import get_ctx, read_result, result_files
from app.evaluation.latency import summarize_latency

router = APIRouter(tags=["telemetry"])


@router.get("/kpis")
def kpis(
    engine: str | None = Query(None, pattern="^(standard|hyde|graph)$"),
    practice_area: str | None = Query(None, pattern="^(tax|grc|deal)$"),
    last: int = Query(500, ge=1, le=5000, description="most recent chat runs to aggregate"),
    n: int = Query(30, ge=1, le=200, description="points in each trend series"),
    ctx: AppContext = Depends(get_ctx),
):
    """Per engine: latency (mean/p50/p95 + breakdown) and citation validity measured from chat runs.
    Recall / faithfulness / entity-relation accuracy come only from the latest benchmark run (``null`` if none)
    - they cannot be measured on ad-hoc questions without gold answers. Nothing is defaulted or hardcoded."""
    rows = [r for r in ctx.history if r.get("kind") == "chat"
            and (engine is None or r["engine"] == engine) and (practice_area is None or r["practice_area"] == practice_area)][-last:]
    bench = None
    files = result_files(ctx)
    if files:
        bench = read_result(files[0], detail=False)
    bench_rows = (bench or {}).get("results", [])
    out: dict[str, Any] = {}
    for e in sorted({r["engine"] for r in rows} | (set(bench["aggregates"]["overall"]) if bench else set())):
        mine = [r for r in rows if r["engine"] == e]
        valid, invalid = sum(r["citations_valid"] for r in mine), sum(r["citations_invalid"] for r in mine)
        agg = (bench or {}).get("aggregates", {}).get("overall", {}).get(e)
        out[e] = {
            "chat_runs": len(mine),
            "latency": summarize_latency([r["timings"] for r in mine]).model_dump() if mine else None,
            "parallel_runs": sum(bool(r.get("parallel")) for r in mine),
            "citation_validity": (valid / (valid + invalid)) if (valid + invalid) else None,
            "gap_rate": (sum(r["gap"] for r in mine) / len(mine)) if mine else None,
            "mean_iterations": (sum(r["iterations"] for r in mine) / len(mine)) if mine else None,
            "series": {
                # last n chat runs of this engine, oldest first: the measured latency of each
                "latency": [{"ts": r["ts"], **{k: r["timings"].get(k) for k in ("total_ms", "retrieval_ms", "graph_traversal_ms", "llm_ms", "other_ms")}}
                            for r in mine[-n:]],
                # per-question values of the latest benchmark run (None = not measurable for that question)
                "benchmark": {k: [{"qid": r["qid"], "value": r.get(k)} for r in bench_rows if r["engine"] == e and not r.get("error")][-n:]
                              for k in ("recall", "faithfulness", "er_link_f1")} if bench else None,
            },
            "benchmark": ({k: agg[k] for k in ("recall", "faithfulness", "faithfulness_strict", "citation_validity",
                                               "er_link_f1", "er_triple_coverage", "n_questions")} if agg else None),
        }
    return {"engines": out, "history_runs": len(rows),
            "benchmark_run": ({"run_id": bench["run_id"], "created_at": bench["created_at"],
                               "llm_mode": bench["config"]["llm_mode"], "n_questions": bench["config"]["n_questions"],
                               "graph_build_er": {k: bench["graph_build_er"][k] for k in
                                                  ("entity_resolution_accuracy", "links_correct", "links_total", "triple_recall", "correct_triples",
                                                   "gold_triples", "triple_precision", "triple_f1")}}
                              if bench else None)}
