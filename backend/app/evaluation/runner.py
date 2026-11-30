"""Benchmark runner: all engines x gold questions -> KPIs -> data/eval/results/<run_id>.json."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from app.config import Hyperparams
from app.engines import EngineDeps, build_engine, make_state, run_engine
from app.evaluation.aggregate import summarize
from app.evaluation.er_accuracy import GoldGraphMapper, evaluate_build, evaluate_query_er
from app.evaluation.faithfulness import Decomposer, Judge, evaluate_faithfulness
from app.evaluation.gold import GoldQuestion, GoldSet, select_questions
from app.evaluation.recall import candidate_chunk_ids, context_chunk_ids, retrieval_context_recall

log = logging.getLogger(__name__)
ENGINES = ("standard", "hyde", "graph")
Progress = Callable[[str], None]


def safe_run_id(run_id: str) -> str:
    """Restrict a run id to a filename-safe token."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", run_id):
        raise ValueError(f"invalid run id {run_id!r}: use letters, digits, '_', '-', '.'")
    return run_id


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


class BenchmarkRunner:
    """Runs the engines over gold questions and scores them. Engine/LLM calls are blocking, so they are
    pushed to worker threads (``asyncio.to_thread``) behind a semaphore (``concurrency``).

    Note: with ``concurrency > 1`` runs overlap and compete for CPU/network, which inflates latency;
    use ``concurrency=1`` for latency benchmarking.
    """

    def __init__(
        self,
        deps: EngineDeps,
        gold: GoldSet,
        decomposer: Decomposer,
        judge: Judge,
        *,
        engines: Sequence[str] = ENGINES,
        rerank_mode: str = "cross_encoder",
        concurrency: int = 1,
        warmup: int = 1,
        llm_mode: str = "llm",
        hyperparams: Hyperparams | None = None,
        state_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.deps, self.gold, self.decomposer, self.judge = deps, gold, decomposer, judge
        self.engines = list(engines)
        self.rerank_mode, self.concurrency, self.warmup = rerank_mode, max(1, concurrency), warmup
        self.llm_mode, self.hyperparams = llm_mode, hyperparams
        self.state_overrides = state_overrides or {}
        self.compiled = {e: build_engine(e, deps) for e in self.engines}
        self.mapper = GoldGraphMapper(deps.graph, gold)

    # ----------------------------------------------------------- one run
    def run_one(self, q: GoldQuestion, engine: str) -> dict[str, Any]:
        """Run one engine on one question and compute its KPIs."""
        base = {"qid": q.qid, "type": q.type, "area": q.practice_area, "engine": engine, "question": q.question}
        state = make_state(q.question, engine=engine, practice_area=q.practice_area,  # type: ignore[arg-type]
                           rerank_mode=self.rerank_mode, hyperparams=self.hyperparams, **self.state_overrides)
        try:
            out = run_engine(self.compiled[engine], state)
        except Exception as exc:
            log.exception("engine %s failed on %s", engine, q.qid)
            return {**base, "error": f"{type(exc).__name__}: {exc}"}

        chunks = self.deps.chunks
        ctx_ids, cand_ids = context_chunk_ids(out), candidate_chunk_ids(out)
        ctx_docs = chunks.get_many(ctx_ids)
        rec = retrieval_context_recall(q.facts, ctx_docs)
        rec_c = retrieval_context_recall(q.facts, chunks.get_many(cand_ids))

        tags = {c.tag: c.chunk_id for c in out.get("citations", [])}
        text = {d.metadata["chunk_id"]: d.page_content for d in ctx_docs}
        faith = evaluate_faithfulness(out.get("answer", ""), tags, text, self.decomposer, self.judge,
                                      out.get("citation_warnings", []))
        qer = None
        if engine == "graph":
            qer = evaluate_query_er(q, out.get("linked_entities", []), self.deps.graph, self.gold, self.mapper,
                                    out.get("graph_hops", 2))
        return {
            **base,
            "recall": rec.value, "recall_candidates": rec_c.value,
            "faithfulness": faith.value, "faithfulness_strict": faith.strict,
            "citation_validity": faith.citation_validity,
            "uncited_rate": (faith.uncited / faith.n_claims) if faith.n_claims else None,
            "er_link_precision": qer.precision if qer else None, "er_link_recall": qer.recall if qer else None,
            "er_link_f1": qer.f1 if qer else None, "er_triple_coverage": qer.triple_coverage if qer else None,
            "timings": out["timings"],
            "detail": {
                "answer": out.get("answer", ""), "gaps": out.get("gaps", []),
                "citations": [c.model_dump() for c in out.get("citations", [])],
                "citation_warnings": out.get("citation_warnings", []), "errors": out.get("errors", []),
                "context": [{"chunk_id": d.metadata["chunk_id"], "doc": d.metadata["doc_id"],
                             "page": d.metadata.get("page"), "section": d.metadata.get("section")} for d in ctx_docs],
                "recall": rec.model_dump(), "recall_candidates": rec_c.model_dump(),
                "faithfulness": faith.model_dump(), "query_er": qer.model_dump() if qer else None,
                "linked_entities": out.get("linked_entities", []), "iterations": out.get("iteration", 0),
                "graph_hops": out.get("graph_hops"), "hyde_passages": out.get("hyde_passages", []),
                "nodes": [{"node": e["node"], "status": e["status"], "ms": e["duration_ms"]} for e in out["events"]],
            },
        }

    # ------------------------------------------------------------ batch
    async def run_async(self, questions: Sequence[GoldQuestion], progress: Progress | None = None) -> list[dict[str, Any]]:
        """Run every (question, engine) pair with at most ``concurrency`` in flight."""
        sem = asyncio.Semaphore(self.concurrency)
        done = 0
        total = len(questions) * len(self.engines)

        async def one(q: GoldQuestion, e: str) -> dict[str, Any]:
            nonlocal done
            async with sem:
                row = await asyncio.to_thread(self.run_one, q, e)
            done += 1
            if progress:
                progress(f"[{done}/{total}] {q.qid} {e}" + (f"  ERROR {row['error']}" if row.get("error") else ""))
            return row

        return list(await asyncio.gather(*(one(q, e) for q in questions for e in self.engines)))

    def run(self, questions: Sequence[GoldQuestion], run_id: str, progress: Progress | None = None,
            limit: int | None = None) -> dict[str, Any]:
        """Full benchmark: warm-up, scored runs, graph-build ER, aggregation. Returns the result dict."""
        started = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        for e in self.engines:  # warm-up (model loads, caches) is run and discarded
            for q in list(questions)[: self.warmup]:
                self.run_one(q, e)
                if progress:
                    progress(f"[warmup] {q.qid} {e}")
        rows = asyncio.run(self.run_async(questions, progress))
        build = evaluate_build(self.deps.graph, self.gold, self.mapper)
        return {
            "run_id": run_id, "created_at": started.isoformat(), "duration_s": round(time.perf_counter() - t0, 2),
            "config": {
                "engines": self.engines, "n_questions": len(questions), "limit": limit, "qids": [q.qid for q in questions],
                "concurrency": self.concurrency, "warmup": self.warmup, "rerank_mode": self.rerank_mode,
                "llm_mode": self.llm_mode, "judge": f"{self.judge.name}+{self.decomposer.name}",
                "hyperparams": (self.hyperparams.model_dump() if self.hyperparams else None),
                "gold_questions_total": len(self.gold.questions), "git_commit": _git_commit(Path(__file__).parents[3]),
                "index": self.deps.graph.stats(),
            },
            "graph_build_er": build.model_dump(),
            "results": rows,
            "aggregates": summarize(rows),
        }


def save_results(result: dict[str, Any], out_dir: Path | str) -> Path:
    """Write ``<out_dir>/<run_id>.json`` atomically and return its path."""
    path = Path(out_dir) / f"{safe_run_id(result['run_id'])}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


# ------------------------------------------------------------------ tables
def _fmt(m: dict[str, Any] | None, pct: bool = True) -> str:
    if not m:
        return "  n/a"
    return f"{m['mean'] * 100:5.1f}" if pct else f"{m['mean']:6.0f}"


def format_table(title: str, groups: dict[str, dict[str, Any]], group_label: str = "group") -> str:
    """One text table: rows = group x engine; recall/faithfulness/etc in %, latency in ms."""
    head = (f"{group_label:<16}{'engine':<9}{'n':>3} {'RCR%':>6} {'Faith%':>7} {'Strict%':>8} {'CiteOK%':>8} "
            f"{'Uncited%':>9} {'ERlinkF1%':>10} {'ERtriple%':>10} | {'retr':>6} {'graph':>6} {'llm':>6} {'mean':>6} {'p50':>6} {'p95':>6}")
    lines = [title, head, "-" * len(head)]
    for g, engines in groups.items():
        for e, a in engines.items():
            lat = a["latency"]
            b = lat["buckets"]
            tot = lat["total"]
            lines.append(
                f"{g:<16}{e:<9}{a['n_questions']:>3} {_fmt(a['recall']):>6} {_fmt(a['faithfulness']):>7} "
                f"{_fmt(a['faithfulness_strict']):>8} {_fmt(a['citation_validity']):>8} {_fmt(a['uncited_rate']):>9} "
                f"{_fmt(a['er_link_f1']):>10} {_fmt(a['er_triple_coverage']):>10} | "
                f"{b['retrieval_ms']['mean'] if 'retrieval_ms' in b else 0:6.0f} "
                f"{b['graph_traversal_ms']['mean'] if 'graph_traversal_ms' in b else 0:6.0f} "
                f"{b['llm_ms']['mean'] if 'llm_ms' in b else 0:6.0f} "
                f"{tot['mean'] if tot else 0:6.0f} {tot['p50'] if tot else 0:6.0f} {tot['p95'] if tot else 0:6.0f}")
    return "\n".join(lines)


def format_report(result: dict[str, Any]) -> str:
    """Printable summary: header, overall / by-type / by-area tables, graph-build ER."""
    c, agg, er = result["config"], result["aggregates"], result["graph_build_er"]
    notes = []
    if c["llm_mode"] != "llm":
        notes.append("!! OFFLINE RUN: answers come from an extractive stand-in and faithfulness from a lexical "
                     "proxy judge - these are NOT LLM quality results (only recall, ER and latency of the "
                     "retrieval side are meaningful).")
    if c["concurrency"] > 1:
        notes.append(f"!! concurrency={c['concurrency']}: latencies include contention between parallel runs.")
    parts = [f"run {result['run_id']}  |  {c['n_questions']} questions x {len(c['engines'])} engines  |  "
             f"llm_mode={c['llm_mode']}  judge={c['judge']}  rerank={c['rerank_mode']}  warmup={c['warmup']}",
             *notes, "",
             format_table("OVERALL (KPIs in %, latency in ms; RCR = retrieval context recall)", {"all": agg["overall"]}),
             "", format_table("BY QUESTION TYPE", agg["by_type"], "type"),
             "", format_table("BY PRACTICE AREA", agg["by_area"], "area"), "",
             f"graph build ER (gold-wide, query independent): entity resolution {_pct(er['entity_resolution_accuracy'])}%"
             f" ({er['links_correct']}/{er['links_total']} surface links) | gold triples recall {_pct(er['triple_recall'])}% "
             f"({er['correct_triples']}/{er['gold_triples']}) precision(lower bound) {_pct(er['triple_precision'])}% "
             f"({er['correct_edges']}/{er['considered_edges']}) F1 {_pct(er['triple_f1'])}%",
             "n/a = not applicable (e.g. entity-linking KPIs exist only for the graph engine) or no data."]
    return "\n".join(parts)


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}"
