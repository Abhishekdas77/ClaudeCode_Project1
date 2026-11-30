"""Shared LangGraph state (docs/ARCHITECTURE.md section 2) used by all three engines."""

from __future__ import annotations

import operator
import uuid
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from app.config import Hyperparams, get_settings

Engine = Literal["standard", "hyde", "graph"]
RerankMode = Literal["cross_encoder", "llm", "none"]
NODE_NAMES = ("expand", "hyde_expand", "vector", "bm25", "graph", "fuse", "rerank", "evidence_check",
              "expand_hop", "synthesize")


class Hit(BaseModel):
    """One retrieval result (a chunk) from some retrieval list."""

    chunk_id: str
    score: float
    source: Literal["vector", "bm25", "graph", "hyde", "fused"]
    rank: int
    via_query: str | None = None
    graph_path: list[str] | None = None
    ranks: dict[str, int] = Field(default_factory=dict, description="per-list ranks (fused hits)")


class Citation(BaseModel):
    """A validated citation that resolves to a retrieved chunk."""

    citation_id: str
    chunk_id: str
    doc: str
    page: int | None = None
    section: str | None = None
    tag: str = Field(description="exact inline tag, e.g. [Doc · p.1 · §Clause 9.2]")
    quote: str | None = None


def merge_sum(a: dict[str, float] | None, b: dict[str, float] | None) -> dict[str, float]:
    """Reducer: add numeric values key-wise (parallel branches / loop iterations accumulate)."""
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = round(out.get(k, 0.0) + v, 3)
    return out


class RAGState(TypedDict, total=False):
    """State shared by every node of every engine."""

    run_id: str
    query: str
    practice_area: Literal["tax", "grc", "deal"]  # selects the guardrail block
    engine: Engine
    hyperparams: Hyperparams
    top_k: int
    rerank_top_n: int
    rerank_mode: RerankMode
    min_evidence_chunks: int
    # UI controls
    enabled_nodes: dict[str, bool]  # missing = enabled; disabled node = passthrough
    enabled_edges: dict[str, bool]  # reserved for the Tab-3 edge toggles
    selected_node_ids: list[str]  # KG canvas selection (empty/None = no restriction)
    selected_edge_ids: list[str]
    area_filter: list[str] | None  # restrict retrieval to these practice-area corpora
    doc_filter: list[str] | None
    # retrieval
    expanded_queries: list[str]
    hyde_passages: list[str]
    linked_entities: list[str]
    vector_hits: list[Hit]
    bm25_hits: list[Hit]
    graph_hits: list[Hit]
    fused: list[Hit]
    reranked: list[Hit]
    # graph loop
    graph_hops: int
    iteration: int
    max_iterations: int
    evidence_ok: bool
    evidence_reason: str
    # output
    answer: str
    context_chunk_ids: list[str]
    citations: list[Citation]
    gaps: list[str]
    citation_warnings: list[str]
    # telemetry
    timings: Annotated[dict[str, float], merge_sum]
    events: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]


def make_state(
    query: str,
    *,
    engine: Engine = "graph",
    practice_area: str = "tax",
    hyperparams: Hyperparams | None = None,
    **overrides: Any,
) -> RAGState:
    """Build an initial state with sensible defaults (any key can be overridden)."""
    state: RAGState = {
        "run_id": uuid.uuid4().hex[:12], "query": query, "engine": engine, "practice_area": practice_area,  # type: ignore[typeddict-item]
        "hyperparams": hyperparams or get_settings().hyperparams,
        "top_k": 5, "rerank_top_n": 5, "rerank_mode": "cross_encoder", "min_evidence_chunks": 2,
        "enabled_nodes": {}, "enabled_edges": {}, "selected_node_ids": [], "selected_edge_ids": [],
        "area_filter": None, "doc_filter": None,
        "expanded_queries": [], "hyde_passages": [], "linked_entities": [],
        "vector_hits": [], "bm25_hits": [], "graph_hits": [], "fused": [], "reranked": [],
        "graph_hops": (hyperparams or get_settings().hyperparams).graph_hops_k, "iteration": 0, "max_iterations": 2,
        "evidence_ok": True, "evidence_reason": "", "answer": "", "context_chunk_ids": [], "citations": [], "gaps": [],
        "citation_warnings": [], "timings": {}, "events": [], "errors": [],
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state
