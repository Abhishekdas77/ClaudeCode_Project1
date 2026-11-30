"""Business logic behind the routes: chat, ingestion, benchmark."""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from app.api.context import AppContext, Job
from app.api.errors import ApiError
from app.api.schemas import BenchmarkRequest, ChatRequest
from app.engines import build_engine, make_state, run_engine
from app.engines.topology import all_edge_ids, all_node_ids
from app.pipeline.ingestion import SUPPORTED_SUFFIXES, make_doc_id

log = logging.getLogger("api")
ENGINES = ("standard", "hyde", "graph")
SNIPPET_CHARS = 300


# ------------------------------------------------------------------- chat
@dataclasses.dataclass
class PreparedChat:
    """A validated chat request with every effective setting resolved."""

    req: ChatRequest
    engines: list[str]
    state_kwargs: dict[str, Any]
    effective: dict[str, Any]


def prepare_chat(ctx: AppContext, req: ChatRequest) -> PreparedChat:
    """Validate a chat request and merge request overrides with global params, toggles and selection."""
    if ctx.llm is None:
        raise ApiError(503, "llm_not_configured",
                       "No LLM is configured. Set LLM_PROVIDER, the API key and the model in .env "
                       "(or start the server with --offline-llm for a plumbing-only stand-in).")
    unknown_n = set(req.enabled_nodes or {}) - all_node_ids()
    unknown_e = set(req.enabled_edges or {}) - all_edge_ids()
    if unknown_n or unknown_e:
        raise ApiError(422, "unknown_toggle", "unknown node or edge id",
                       {"nodes": sorted(unknown_n), "edges": sorted(unknown_e)})
    p = ctx.params
    try:
        hp = p.hyperparams.with_overrides(req.hyperparams)
    except ValidationError as exc:
        raise ApiError(422, "invalid_hyperparams", "hyperparameter override is invalid",
                       [{"loc": [str(x) for x in e["loc"]], "message": e["msg"]} for e in exc.errors()]) from exc
    nodes = {**ctx.toggles["nodes"], **(req.enabled_nodes or {})}
    edges = {**ctx.toggles["edges"], **(req.enabled_edges or {})}
    sel = ctx.selection if req.use_selection and ctx.selection.apply_to_retrieval else None
    kwargs = dict(
        practice_area=req.practice_area, hyperparams=hp, top_k=req.top_k or p.top_k,
        rerank_top_n=req.rerank_top_n or p.rerank_top_n, rerank_mode=req.rerank_mode or p.rerank_mode,
        max_iterations=p.max_iterations if req.max_iterations is None else req.max_iterations,
        min_evidence_chunks=p.min_evidence_chunks, enabled_nodes=nodes, enabled_edges=edges,
        selected_node_ids=list(sel.node_ids) if sel else [], selected_edge_ids=list(sel.edge_ids) if sel else [],
        area_filter=list(req.area_filter) if req.area_filter else None, doc_filter=req.doc_filter)
    engines = list(ENGINES) if req.engine == "all" else [req.engine]
    effective = {"enabled_nodes": nodes, "enabled_edges": edges, "hyperparams": hp.model_dump(),
                 "rerank_mode": kwargs["rerank_mode"], "top_k": kwargs["top_k"],
                 "selection_applied": bool(sel and (sel.node_ids or sel.edge_ids))}
    return PreparedChat(req, engines, kwargs, effective)


def format_result(out: dict[str, Any], deps: Any, effective: dict[str, Any], parallel: bool) -> dict[str, Any]:
    """JSON-ready engine result: answer, citations with chunk snippets, retrieved list, timings."""
    chunks = {c.metadata["chunk_id"]: c for c in deps.chunks.get_many(
        list(dict.fromkeys([*out.get("context_chunk_ids", []), *[h.chunk_id for h in out.get("reranked", [])],
                            *[c.chunk_id for c in out.get("citations", [])]])))}

    def meta(cid: str) -> dict[str, Any]:
        m = chunks[cid].metadata if cid in chunks else {}
        # same fallback as the citation tag: DOCX/JSON chunks have no single ``section``, only ``sections``
        return {"doc": m.get("doc_id"), "page": m.get("page"),
                "section": m.get("section") or next(iter(m.get("sections") or []), None)}

    def snippet(cid: str) -> str:
        text = re.sub(r"\s+", " ", chunks[cid].page_content).strip() if cid in chunks else ""
        return text[:SNIPPET_CHARS] + ("..." if len(text) > SNIPPET_CHARS else "")

    retrieved_src = out.get("reranked") or out.get("fused") or out.get("vector_hits") or []
    return {
        "engine": out["engine"], "run_id": out["run_id"], "answer": out.get("answer", ""),
        "citations": [{"citation_id": c.citation_id, "tag": c.tag, "chunk_id": c.chunk_id, **meta(c.chunk_id),
                       "snippet": snippet(c.chunk_id)} for c in out.get("citations", [])],
        "gaps": out.get("gaps", []), "citation_warnings": out.get("citation_warnings", []),
        "retrieved": [{"chunk_id": h.chunk_id, "rank": h.rank, "score": round(h.score, 6), "source": h.source,
                       "graph_path": h.graph_path, **meta(h.chunk_id)} for h in retrieved_src],
        "linked_entities": out.get("linked_entities", []), "iterations": out.get("iteration", 0),
        "graph_hops": out.get("graph_hops"), "hyde_passages_count": len(out.get("hyde_passages", [])),
        "timings": out["timings"], "errors": out.get("errors", []), "effective": effective,
        "timings_note": "measured while the engines ran in parallel" if parallel else "measured in isolation",
    }


def run_chat(ctx: AppContext, prepared: PreparedChat, sink: Callable[[dict[str, Any]], None] | None = None) -> list[dict[str, Any]]:
    """Run the requested engine(s); ``sink`` receives per-node events."""
    deps = ctx.deps()
    if sink:
        deps = dataclasses.replace(deps, event_sink=sink)
    parallel = len(prepared.engines) > 1

    def one(engine: str) -> dict[str, Any]:
        state = make_state(prepared.req.query, engine=engine, **prepared.state_kwargs)  # type: ignore[arg-type]
        out = run_engine(build_engine(engine, deps), state)
        res = format_result(out, deps, prepared.effective, parallel)
        valid = len(out.get("citations", []))
        invalid = sum(1 for w in out.get("citation_warnings", []) if w.startswith("removed citation"))
        ctx.record_run({
            "kind": "chat", "engine": engine, "practice_area": prepared.req.practice_area,
            "timings": {k: out["timings"].get(k, 0.0) for k in
                        ("retrieval_ms", "graph_traversal_ms", "llm_ms", "other_ms", "total_ms")},
            "citations_valid": valid, "citations_invalid": invalid,
            "gap": bool(out.get("gaps")) and not out.get("citations"), "iterations": out.get("iteration", 0),
            "parallel": parallel})
        return res

    if not parallel:
        return [one(prepared.engines[0])]
    with ThreadPoolExecutor(max_workers=len(prepared.engines)) as pool:
        return list(pool.map(one, prepared.engines))


# ----------------------------------------------------------------- ingest
MAGIC = {".pdf": (b"%PDF",), ".docx": (b"PK\x03\x04",)}


def safe_filename(name: str) -> str:
    """Basename only, restricted charset (blocks path traversal)."""
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9_.\- ]+", "_", base).strip(" .")
    return base or "upload"


def validate_upload(name: str, head: bytes, data: bytes | None = None) -> str:
    """Return the sanitised filename or raise ``ApiError`` (unsupported type / empty / content mismatch).

    ``data`` (the whole file) enables content checks for the text formats (JSON must parse, CSV must be UTF-8).
    """
    safe = safe_filename(name)
    ext = Path(safe).suffix.lower()
    if ext not in SUPPORTED_SUFFIXES:
        raise ApiError(415, "unsupported_file_type", f"{safe}: unsupported type {ext or '(none)'}",
                       {"supported": sorted(SUPPORTED_SUFFIXES)})
    if data is not None and not data.strip():
        raise ApiError(422, "empty_file", f"{safe}: the file is empty")
    if ext in MAGIC and not head.startswith(MAGIC[ext]):
        raise ApiError(415, "file_content_mismatch", f"{safe}: content does not look like a {ext[1:].upper()} file")
    if data is not None and ext in (".json", ".csv"):
        try:
            text = data.decode("utf-8-sig")
            if ext == ".json":
                json.loads(text)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ApiError(415, "file_content_mismatch", f"{safe}: not valid UTF-8 {ext[1:].upper()}") from exc
    return safe


def run_ingest_job(ctx: AppContext, job: Job, files: list[Path], practice_area: str | None, *, rebuild: bool = False,
                   areas: dict[Path, str | None] | None = None, extra: dict[str, Any] | None = None) -> None:
    """Worker: ingest files (or, with ``rebuild``, rebuild the whole index from them), emitting the 6 pipeline steps."""
    def progress(e: dict[str, Any]) -> None:
        job.emit("step", e)

    try:
        job.status = "queued"
        with ctx.ingest_lock:  # one ingestion at a time
            job.status = "running"
            ctx.indexer.hp = ctx.params.hyperparams
            stats = ctx.indexer.ingest_files(files, practice_area, progress=progress, rebuild=rebuild, areas=areas)
            job.emit("step", {"step": 6, "name": "engine_ready", "status": "running", "done": None, "total": None, "detail": {}})
            ctx.invalidate_deps()
            deps = ctx.deps()
            for engine in ENGINES:  # compile all three engines against the fresh index
                build_engine(engine, deps)
            job.emit("step", {"step": 6, "name": "engine_ready", "status": "done", "done": None, "total": None,
                              "detail": {"engines": list(ENGINES), **stats.totals}})
            job.finish({**stats.as_dict(), **(extra or {})})
    except Exception as exc:
        log.exception("ingest job %s failed", job.id)
        job.fail("ingest_failed", f"{type(exc).__name__}: {str(exc)[:300]}")


# -------------------------------------------------------------- benchmark
def run_benchmark_job(ctx: AppContext, job: Job, req: BenchmarkRequest, run_id: str) -> None:
    """Worker: run the benchmark and stream progress lines as job events."""
    from app.evaluation.faithfulness import LexicalJudge, LLMDecomposer, LLMJudge, SentenceDecomposer
    from app.evaluation.gold import filter_questions, load_gold, select_questions
    from app.evaluation.runner import BenchmarkRunner, save_results

    try:
        with ctx.benchmark_lock:
            job.status = "running"
            gold = load_gold(ctx.gold_path)  # type: ignore[arg-type]
            questions = select_questions(filter_questions(gold.questions, req.practice_areas, req.question_types, req.qids), req.limit)
            decomposer, judge, mode = make_judges(ctx)
            runner = BenchmarkRunner(ctx.deps(), gold, decomposer, judge, engines=req.engines,
                                     rerank_mode=req.rerank_mode or ctx.params.rerank_mode,
                                     concurrency=req.concurrency, warmup=req.warmup, llm_mode=mode,
                                     hyperparams=ctx.params.hyperparams)
            total = len(questions) * len(req.engines)
            job.emit("progress", {"message": "started", "done": 0, "total": total, "run_id": run_id})
            counter = {"done": 0}

            def progress(msg: str) -> None:
                if not msg.startswith("[warmup]"):
                    counter["done"] += 1
                job.emit("progress", {"message": msg, "done": counter["done"], "total": total, "run_id": run_id})

            result = runner.run(questions, run_id, progress=progress, limit=req.limit)
            path = save_results(result, ctx.results_dir)
            job.finish({"run_id": run_id, "path": path.name, "n_questions": len(questions),
                        "duration_s": result["duration_s"], "llm_mode": mode})
    except Exception as exc:
        log.exception("benchmark job %s failed", job.id)
        job.fail("benchmark_failed", f"{type(exc).__name__}: {str(exc)[:300]}")


def make_judges(ctx: AppContext) -> tuple[Any, Any, str]:
    """Claim decomposer + faithfulness judge: the real LLM, or the lexical proxy when running offline."""
    from app.evaluation.faithfulness import LexicalJudge, LLMDecomposer, LLMJudge, SentenceDecomposer

    if ctx.offline:
        return SentenceDecomposer(), LexicalJudge(), "offline"
    return LLMDecomposer(ctx.llm), LLMJudge(ctx.llm), "llm"


# ---------------------------------------------------------------- workflow compare
def effective_toggles(ctx: AppContext) -> tuple[dict[str, bool], dict[str, bool]]:
    """Every node/edge id with its current on/off state (unset = on)."""
    nodes = {n: ctx.toggles["nodes"].get(n, True) for n in sorted(all_node_ids())}
    edges = {e: ctx.toggles["edges"].get(e, True) for e in sorted(all_edge_ids())}
    return nodes, edges


def _off(flags: dict[str, bool]) -> list[str]:
    return [k for k, v in flags.items() if not v]


def _context_rows(deps: Any, chunk_ids: list[str]) -> list[dict[str, Any]]:
    rows = []
    for rank, d in enumerate(deps.chunks.get_many(chunk_ids), start=1):
        m = d.metadata
        text = re.sub(r"\s+", " ", d.page_content).strip()
        rows.append({"chunk_id": m["chunk_id"], "rank": rank, "doc": m.get("doc_id"), "page": m.get("page"),
                     "section": m.get("section") or next(iter(m.get("sections") or []), None),
                     "snippet": text[:200] + ("..." if len(text) > 200 else "")})
    return rows


def compare_phase_adhoc(ctx: AppContext, req: Any, nodes: dict[str, bool], edges: dict[str, bool],
                        sink: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Run a free-text question under one toggle configuration and measure what can be measured without a gold set."""
    from app.evaluation.faithfulness import evaluate_faithfulness

    prepared = prepare_chat(ctx, ChatRequest(query=req.query, practice_area=req.practice_area, engine=req.engine,
                                             enabled_nodes=nodes, enabled_edges=edges, use_selection=True))
    deps = dataclasses.replace(ctx.deps(), event_sink=sink)
    state = make_state(prepared.req.query, engine=req.engine, **prepared.state_kwargs)  # type: ignore[arg-type]
    out = run_engine(build_engine(req.engine, deps), state)
    res = format_result(out, deps, prepared.effective, parallel=False)
    context = _context_rows(deps, list(out.get("context_chunk_ids", [])))
    valid = len(out.get("citations", []))
    invalid = sum(1 for w in out.get("citation_warnings", []) if w.startswith("removed citation"))
    kpis: dict[str, Any] = {
        "recall": None, "faithfulness": None, "faithfulness_strict": None, "er_link_f1": None, "er_triple_coverage": None,
        "citation_validity": (valid / (valid + invalid)) if (valid + invalid) else None}
    if req.score and out.get("answer"):
        decomposer, judge, _ = make_judges(ctx)
        tags = {c.tag: c.chunk_id for c in out.get("citations", [])}
        text = {c.metadata["chunk_id"]: c.page_content for c in deps.chunks.get_many(list(out.get("context_chunk_ids", [])))}
        f = evaluate_faithfulness(out["answer"], tags, text, decomposer, judge, out.get("citation_warnings", []))
        kpis.update(faithfulness=f.value, faithfulness_strict=f.strict, citation_validity=f.citation_validity)
    return {"answer": res["answer"], "gaps": res["gaps"], "citations": res["citations"], "citation_warnings": res["citation_warnings"],
            "context": context, "timings": res["timings"], "errors": res["errors"], "linked_entities": res["linked_entities"],
            "iterations": res["iterations"], "kpis": kpis,
            "nodes": [{"node": e["node"], "status": e["status"], "ms": e["duration_ms"]} for e in out["events"] if e["status"] != "started"]}


def compare_phase_gold(ctx: AppContext, q: Any, gold: Any, req: Any, nodes: dict[str, bool], edges: dict[str, bool],
                       sink: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Run a gold question through the benchmark runner (same scoring as the Benchmark tab) under one configuration."""
    from app.evaluation.runner import BenchmarkRunner

    deps = dataclasses.replace(ctx.deps(), event_sink=sink)
    decomposer, judge, mode = make_judges(ctx)
    runner = BenchmarkRunner(deps, gold, decomposer, judge, engines=[req.engine], rerank_mode=ctx.params.rerank_mode,
                             warmup=0, llm_mode=mode, hyperparams=ctx.params.hyperparams,
                             state_overrides={"enabled_nodes": nodes, "enabled_edges": edges})
    row = runner.run_one(q, req.engine)
    if row.get("error"):
        raise RuntimeError(row["error"])
    d = row["detail"]
    kpis = {k: row.get(k) for k in ("recall", "recall_candidates", "er_link_f1", "er_triple_coverage")}
    kpis.update(faithfulness=row["faithfulness"] if req.score else None,
                faithfulness_strict=row["faithfulness_strict"] if req.score else None,
                citation_validity=row["citation_validity"] if req.score else None)
    if not req.score:  # the cheap proxy judge ran only to keep run_one whole: never report it as a KPI
        valid = len(d["citations"])
        invalid = sum(1 for w in d["citation_warnings"] if w.startswith("removed citation"))
        kpis["citation_validity"] = (valid / (valid + invalid)) if (valid + invalid) else None
    return {"answer": d["answer"], "gaps": d["gaps"], "citations": [{**c, "snippet": ""} for c in d["citations"]],
            "citation_warnings": d["citation_warnings"], "context": _context_rows(deps, [c["chunk_id"] for c in d["context"]]),
            "timings": row["timings"], "errors": d["errors"], "linked_entities": d["linked_entities"],
            "iterations": d["iterations"], "kpis": kpis, "nodes": [{"node": n["node"], "status": n["status"], "ms": n["ms"]} for n in d["nodes"]]}


def run_compare(ctx: AppContext, req: Any, q: Any, gold: Any, emit: Callable[[str, Any], None]) -> None:
    """Run the question under the current toggles, then (unless they already are all-on) with everything on.

    The two runs are sequential so neither one's timings are skewed by the other. Events: ``phase``, ``node``, ``result``, ``done``.
    """
    cur_nodes, cur_edges = effective_toggles(ctx)
    all_nodes, all_edges = {n: True for n in cur_nodes}, {e: True for e in cur_edges}
    identical = cur_nodes == all_nodes and cur_edges == all_edges
    phases = [("current", cur_nodes, cur_edges)] + ([] if identical else [("all_on", all_nodes, all_edges)])
    for i, (name, nodes, edges) in enumerate(phases, start=1):
        emit("phase", {"name": name, "index": i, "of": len(phases),
                       "disabled": {"nodes": _off(nodes), "edges": _off(edges)}})
        sink = lambda e, name=name: emit("node", {**e, "phase": name})  # noqa: E731
        row = (compare_phase_gold(ctx, q, gold, req, nodes, edges, sink) if q is not None
               else compare_phase_adhoc(ctx, req, nodes, edges, sink))
        emit("result", {"phase": name, "disabled": {"nodes": _off(nodes), "edges": _off(edges)}, **row})
    emit("done", {"identical": identical, "engine": req.engine, "qid": q.qid if q else None,
                  "practice_area": q.practice_area if q else req.practice_area, "scored_faithfulness": bool(req.score),
                  "judge": make_judges(ctx)[2] if req.score else None})


def start_thread(target: Callable[..., None], *args: Any) -> threading.Thread:
    t = threading.Thread(target=target, args=args, daemon=True)
    t.start()
    return t
