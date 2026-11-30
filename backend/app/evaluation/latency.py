"""KPI 4 - latency statistics from measured ``state.timings`` (never hardcoded)."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
from pydantic import BaseModel

BUCKETS = ("retrieval_ms", "graph_traversal_ms", "llm_ms", "other_ms")
TOTAL = "total_ms"


class Stat(BaseModel):
    """mean / p50 / p95 (linear interpolation) over ``n`` runs."""

    n: int
    mean: float
    p50: float
    p95: float
    min: float
    max: float


def describe(values: Iterable[float]) -> Stat | None:
    """Summary statistics; ``None`` for an empty input."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return None
    return Stat(n=int(arr.size), mean=float(arr.mean()), p50=float(np.percentile(arr, 50)),
                p95=float(np.percentile(arr, 95)), min=float(arr.min()), max=float(arr.max()))


class LatencySummary(BaseModel):
    """Latency over a set of runs: total + per-bucket stats and the mean breakdown shares."""

    n: int
    total: Stat | None
    buckets: dict[str, Stat]
    share: dict[str, float]  # mean(bucket) / mean(total_ms); can exceed 1 in sum when branches run in parallel


def summarize_latency(timings: Sequence[Mapping[str, float]] | Iterable[Mapping[str, float]]) -> LatencySummary:
    """Aggregate ``timings`` dicts (as produced by ``run_engine``)."""
    rows = list(timings)
    total = describe(t[TOTAL] for t in rows if TOTAL in t)
    buckets = {b: s for b in BUCKETS if (s := describe(t.get(b, 0.0) for t in rows)) is not None}
    share = {b: (s.mean / total.mean if total and total.mean > 0 else 0.0) for b, s in buckets.items()}
    return LatencySummary(n=len(rows), total=total, buckets=buckets, share=share)
