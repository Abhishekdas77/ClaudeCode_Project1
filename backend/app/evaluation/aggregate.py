"""Aggregate per-(question, engine) KPI rows by engine, question type and practice area."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping

from app.evaluation.latency import summarize_latency

KPI_FIELDS = ("recall", "recall_candidates", "faithfulness", "faithfulness_strict", "citation_validity",
              "uncited_rate", "er_link_precision", "er_link_recall", "er_link_f1", "er_triple_coverage")


def mean_n(values: Iterable[float | None]) -> dict[str, float | int] | None:
    """``{"mean", "n"}`` over the non-null values (``None`` if there are none)."""
    v = [x for x in values if x is not None]
    return {"mean": sum(v) / len(v), "n": len(v)} if v else None


def aggregate_group(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """KPI means (with n) and latency statistics for one group of rows (single engine)."""
    ok = [r for r in rows if not r.get("error")]
    out: dict[str, Any] = {"n_questions": len(rows), "n_failed": len(rows) - len(ok)}
    for f in KPI_FIELDS:
        out[f] = mean_n(r.get(f) for r in ok)
    out["latency"] = summarize_latency([r["timings"] for r in ok if r.get("timings")]).model_dump()
    return out


def group_by(rows: list[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str]) -> dict[str, dict[str, Any]]:
    """``{group: {engine: aggregate}}``."""
    buckets: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        buckets[key(r)][r["engine"]].append(r)
    return {g: {e: aggregate_group(rs) for e, rs in sorted(by_engine.items())} for g, by_engine in sorted(buckets.items())}


def summarize(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Overall, by question type and by practice area."""
    return {"overall": group_by(rows, lambda r: "all")["all"] if rows else {},
            "by_type": group_by(rows, lambda r: r["type"]),
            "by_area": group_by(rows, lambda r: r["area"])}
