"""Shared runtime for the engines: dependencies, node wrapper (toggle / timing / events)."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Mapping

from app.engines.state import RAGState
from app.pipeline.graph_store import GraphFilter, GraphStore
from app.pipeline.vector_store import BM25Index, ChunkStore, VectorStore

log = logging.getLogger(__name__)
EventSink = Callable[[dict[str, Any]], None]
BUCKETS = ("retrieval_ms", "graph_traversal_ms", "llm_ms")


@dataclass
class EngineDeps:
    """Everything the engines need; identical for all three engines (same LLM, same stores)."""

    embedder: Any  # BgeEmbedder-like: embed_query / embed_documents
    vectors: VectorStore
    bm25: BM25Index
    chunks: ChunkStore
    graph: GraphStore
    llm: Any  # LangChain chat model (HyDE generation, synthesis, optional LLM rerank)
    reranker: Any | None = None
    event_sink: EventSink | None = None

    def emit(self, event: dict[str, Any]) -> None:
        """Push an event to the streaming sink (exceptions in the sink never break a run)."""
        if self.event_sink:
            try:
                self.event_sink(event)
            except Exception:  # pragma: no cover - defensive
                log.exception("event sink failed")

    @classmethod
    def from_indexer(cls, indexer: Any, llm: Any, reranker: Any | None = None,
                     event_sink: EventSink | None = None) -> "EngineDeps":
        """Build deps from an :class:`~app.pipeline.indexer.Indexer` (loads BM25 from disk if needed)."""
        bm25 = indexer.bm25 if len(indexer.bm25) else indexer.load_bm25()
        return cls(embedder=indexer.embedder, vectors=indexer.vectors, bm25=bm25, chunks=indexer.chunk_store,
                   graph=indexer.graph, llm=llm, reranker=reranker, event_sink=event_sink)


    @classmethod
    def from_paths(cls, paths: Any, embedder: Any, llm: Any, reranker: Any | None = None,
                   event_sink: EventSink | None = None) -> "EngineDeps":
        """Open an existing index on disk (``IndexPaths``) without re-ingesting anything."""
        from app.pipeline.graph_store import NetworkXGraphStore

        return cls(embedder=embedder, vectors=VectorStore(paths.chroma), bm25=BM25Index.load(paths.bm25),
                   chunks=ChunkStore(paths.chunks_db), graph=NetworkXGraphStore.from_file(paths.graph),
                   llm=llm, reranker=reranker, event_sink=event_sink)


class Ctx:
    """Per-node-call context: dependencies plus timing spans for the telemetry buckets."""

    def __init__(self, deps: EngineDeps) -> None:
        self.deps = deps
        self.spans: dict[str, float] = {}

    @contextmanager
    def span(self, bucket: str) -> Iterator[None]:
        """Attribute the wrapped time to ``bucket`` (retrieval_ms | graph_traversal_ms | llm_ms)."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.spans[bucket] = self.spans.get(bucket, 0.0) + (time.perf_counter() - t0) * 1000


def is_enabled(state: Mapping[str, Any], name: str) -> bool:
    """A node is enabled unless ``enabled_nodes[name]`` is explicitly false."""
    return bool((state.get("enabled_nodes") or {}).get(name, True))


def edge_on(state: Mapping[str, Any], edge: str) -> bool:
    """An edge ``"src->dst"`` carries data unless ``enabled_edges[edge]`` is explicitly false."""
    return bool((state.get("enabled_edges") or {}).get(edge, True))


def build_graph_filter(state: Mapping[str, Any]) -> GraphFilter | None:
    """KG-canvas selection -> :class:`GraphFilter` (empty/None selection = no restriction)."""
    nodes, edges = state.get("selected_node_ids") or [], state.get("selected_edge_ids") or []
    if not nodes and not edges:
        return None
    return GraphFilter(node_ids=set(nodes) or None, edge_ids=set(edges) or None)


def _summ(value: Any) -> Any:
    if isinstance(value, list):
        if value and hasattr(value[0], "chunk_id"):
            return {"n": len(value), "top": [h.chunk_id for h in value[:3]]}
        return {"n": len(value)} if value and not isinstance(value[0], str) else (
            value[:3] if len(value) <= 3 else {"n": len(value), "first": value[:2]})
    if isinstance(value, str):
        return value if len(value) <= 100 else value[:100] + "..."
    if isinstance(value, dict):
        return {"keys": sorted(value)[:6]}
    return value


def summarize(data: Mapping[str, Any], keys: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Compact I/O summary for UI events (counts and previews, never full payloads)."""
    skip = {"timings", "events", "errors", "hyperparams", "enabled_nodes", "enabled_edges"}
    return {k: _summ(v) for k, v in data.items() if k not in skip and (keys is None or k in keys)}


_INPUT_KEYS = ("query", "expanded_queries", "linked_entities", "vector_hits", "bm25_hits", "graph_hits",
               "fused", "reranked", "graph_hops", "iteration")


def make_node(
    name: str,
    fn: Callable[[RAGState, Ctx], dict[str, Any]],
    deps: EngineDeps,
    *,
    bucket: str | None,
    passthrough: Callable[[RAGState], dict[str, Any]] | None = None,
) -> Callable[[RAGState], dict[str, Any]]:
    """Wrap a node function with the toggle, timing and event instrumentation.

    * Disabled (``enabled_nodes[name] is False``): ``passthrough(state)`` is returned, the real
      function is not run, and a ``skipped`` event is emitted.
    * Timing: ``Ctx.span`` buckets plus the un-attributed remainder in ``bucket``; the full node
      time is recorded as ``node:<name>``.
    * Errors: logged, reported in ``state.errors`` and an ``error`` event; the passthrough is used
      so the run can still finish.
    """

    def node(state: RAGState) -> dict[str, Any]:
        enabled = is_enabled(state, name)
        base = {"node": name, "engine": state.get("engine"), "run_id": state.get("run_id"),
                "ts": datetime.now(timezone.utc).isoformat()}
        deps.emit({**base, "status": "started", "input": summarize(state, _INPUT_KEYS)})
        ctx, t0 = Ctx(deps), time.perf_counter()
        status, error, update = "ok", None, {}
        try:
            update = fn(state, ctx) if enabled else (passthrough(state) if passthrough else {})
            status = "ok" if enabled else "skipped"
        except Exception as exc:
            log.exception("node %s failed", name)
            status, error = "error", f"{name}: {type(exc).__name__}: {exc}"
            update = passthrough(state) if passthrough else {}
        ms = (time.perf_counter() - t0) * 1000
        timings = dict(ctx.spans)
        if bucket and status != "skipped":
            timings[bucket] = timings.get(bucket, 0.0) + max(ms - sum(ctx.spans.values()), 0.0)
        timings[f"node:{name}"] = ms
        event = {**base, "status": status, "duration_ms": round(ms, 3), "enabled": enabled,
                 "input": summarize(state, _INPUT_KEYS), "output": summarize(update)}
        if error:
            event["error"] = error
        deps.emit(event)
        out: dict[str, Any] = {**update, "timings": {k: round(v, 3) for k, v in timings.items()}, "events": [event]}
        if error:
            out["errors"] = [error]
        return out

    node.__name__ = f"node_{name}"
    return node


def run_engine(compiled: Any, state: RAGState, recursion_limit: int = 40) -> RAGState:
    """Invoke a compiled engine and add ``total_ms`` / ``other_ms`` to ``state.timings``."""
    t0 = time.perf_counter()
    final = compiled.invoke(state, {"recursion_limit": recursion_limit})
    total = (time.perf_counter() - t0) * 1000
    timings = dict(final.get("timings", {}))
    for b in BUCKETS:
        timings.setdefault(b, 0.0)
    timings["total_ms"] = round(total, 3)
    # parallel branches can make the buckets sum to more than wall-clock; clamp at 0
    timings["other_ms"] = round(max(total - sum(timings[b] for b in BUCKETS), 0.0), 3)
    final["timings"] = timings
    return final
