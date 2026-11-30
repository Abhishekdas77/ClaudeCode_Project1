"""POST /benchmark/run, GET /benchmark/results/{run_id}, GET /benchmark/latest (+ progress SSE)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Request

from app.api import services
from app.api.context import AppContext
from app.api.deps import get_ctx, read_result, result_files
from app.api.errors import ApiError
from app.api.schemas import BenchmarkRequest
from app.api.sse import sse_response, stream_job
from app.evaluation.runner import safe_run_id

router = APIRouter(tags=["benchmark"])


@router.post("/benchmark/run", status_code=202)
async def run_benchmark(body: BenchmarkRequest, request: Request, stream: bool = Query(False),
                        ctx: AppContext = Depends(get_ctx)):
    """Start a background benchmark; follow ``events_url`` (SSE ``progress`` events) or pass ``stream=true``."""
    if ctx.llm is None:
        raise ApiError(503, "llm_not_configured", "No LLM is configured for generation/judging")
    if ctx.gold_path is None or not ctx.gold_path.exists():
        raise ApiError(404, "gold_not_found", "gold set not found on the server")
    if ctx.benchmark_lock.locked():
        raise ApiError(409, "benchmark_running", "a benchmark is already running")
    from app.evaluation.gold import filter_questions, load_gold, select_questions

    gold = load_gold(ctx.gold_path)
    unknown = sorted(set(body.qids or []) - {q.qid for q in gold.questions})
    if unknown:
        raise ApiError(422, "unknown_qids", "some question ids are not in the gold set", {"unknown": unknown})
    n = len(select_questions(filter_questions(gold.questions, body.practice_areas, body.question_types, body.qids), body.limit))
    if n == 0:
        raise ApiError(422, "no_questions", "no gold question matches the selected practice areas, question types and ids")
    run_id = body.run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    try:
        safe_run_id(run_id)
    except ValueError as exc:
        raise ApiError(422, "invalid_run_id", str(exc)) from exc
    if (ctx.results_dir / f"{run_id}.json").exists() or run_id in ctx.jobs:
        raise ApiError(409, "run_exists", f"run id {run_id!r} already exists")
    job = ctx.new_job("benchmark", job_id=run_id)
    job.meta = {"run_id": run_id, "llm_mode": "offline" if ctx.offline else "llm", "n_questions": n}
    services.start_thread(services.run_benchmark_job, ctx, job, body, run_id)
    if stream:
        return sse_response(stream_job(job, request))
    return {"run_id": run_id, "status": job.status, "llm_mode": job.meta["llm_mode"],
            "events_url": f"/api/benchmark/runs/{run_id}/events", "results_url": f"/api/benchmark/results/{run_id}"}


def _job(ctx: AppContext, run_id: str):
    job = ctx.jobs.get(run_id)
    if job is None or job.kind != "benchmark":
        raise ApiError(404, "run_not_found", f"no benchmark run {run_id!r} in this server session")
    return job


@router.get("/benchmark/runs/{run_id}")
def run_status(run_id: str, ctx: AppContext = Depends(get_ctx)):
    return _job(ctx, run_id).summary()


@router.get("/benchmark/runs/{run_id}/events")
async def run_events(run_id: str, request: Request, ctx: AppContext = Depends(get_ctx)):
    return sse_response(stream_job(_job(ctx, run_id), request))


@router.get("/benchmark/results")
def list_results(ctx: AppContext = Depends(get_ctx)):
    """Saved benchmark runs, newest first (a summary of each; open one with /benchmark/results/{run_id})."""
    out = []
    for path in result_files(ctx):
        try:
            d = read_result(path, detail=False)
            c = d["config"]
            out.append({"run_id": d["run_id"], "created_at": d["created_at"], "duration_s": d.get("duration_s"), "n_questions": c["n_questions"],
                        "engines": c["engines"], "llm_mode": c["llm_mode"], "judge": c.get("judge"), "rerank_mode": c.get("rerank_mode"),
                        "areas": sorted({r["area"] for r in d["results"]}), "types": sorted({r["type"] for r in d["results"]})})
        except (ValueError, KeyError):  # an unreadable or foreign file in the folder must not break the list
            continue
    return {"runs": out}


@router.get("/benchmark/reference")
def reference():
    """The PDF's reference expectations (``docs/reference_expectations.yaml``), explicitly tagged: expectations, not results."""
    import yaml

    from app.config import PROJECT_ROOT

    path = PROJECT_ROOT / "docs" / "reference_expectations.yaml"
    if not path.exists():
        raise ApiError(404, "reference_not_found", "docs/reference_expectations.yaml does not exist")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"kind": "reference_expectation", "source": data.get("source"), "note": data.get("note"), "latency_ms": data.get("latency_ms", {})}


@router.get("/benchmark/latest")
def latest(detail: bool = Query(False), ctx: AppContext = Depends(get_ctx)):
    files = result_files(ctx)
    if not files:
        raise ApiError(404, "no_results", "no benchmark has been run yet")
    return read_result(files[0], detail)


@router.get("/benchmark/results/{run_id}")
def results(run_id: str, detail: bool = Query(False, description="include per-question answers/claims (large)"),
            ctx: AppContext = Depends(get_ctx)):
    try:
        safe_run_id(run_id)
    except ValueError as exc:
        raise ApiError(422, "invalid_run_id", str(exc)) from exc
    path = ctx.results_dir / f"{run_id}.json"
    if path.exists():
        return read_result(path, detail)
    job = ctx.jobs.get(run_id)
    if job is not None and job.kind == "benchmark" and not job.finished:
        events = job.snapshot_events()
        from fastapi.responses import JSONResponse

        return JSONResponse({"run_id": run_id, "status": job.status, "progress": events[-1]["data"] if events else None},
                            status_code=202)
    if job is not None and job.error:
        raise ApiError(500, "benchmark_failed", job.error["message"])
    raise ApiError(404, "run_not_found", f"no results for run {run_id!r}")
