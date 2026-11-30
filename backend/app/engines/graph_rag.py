"""Engine 3: Graph RAG.

START -> expand -> (vector | bm25 | graph, in parallel) -> fuse (RRF) -> rerank -> evidence_check
      -> [insufficient and iterations left] expand_hop -> graph -> fuse -> rerank -> evidence_check ...
      -> synthesize -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.engines.retrieval import (
    check_passthrough, expand_passthrough, fuse_passthrough, graph_passthrough, make_bm25, make_evidence_check,
    make_expand, make_expand_hop, make_fuse, make_graph, make_rerank, make_vector, rerank_passthrough,
    route_after_check,
)
from app.engines.runtime import EngineDeps, make_node
from app.engines.state import RAGState
from app.engines.synthesis import make_synthesize, synthesize_passthrough


def build_graph_rag(deps: EngineDeps):
    """Compile the Graph-RAG graph (with the conditional cyclic hop-expansion edge)."""
    g = StateGraph(RAGState)
    n = lambda name, fn, bucket, pt=None: g.add_node(name, make_node(name, fn, deps, bucket=bucket, passthrough=pt))  # noqa: E731
    n("expand", make_expand(deps), "graph_traversal_ms", expand_passthrough)
    n("vector", make_vector(deps, candidates=True), "retrieval_ms", lambda s: {"vector_hits": []})
    n("bm25", make_bm25(deps), "retrieval_ms", lambda s: {"bm25_hits": []})
    n("graph", make_graph(deps), "graph_traversal_ms", graph_passthrough)
    n("fuse", make_fuse(deps), "retrieval_ms", fuse_passthrough)
    n("rerank", make_rerank(deps), "retrieval_ms", rerank_passthrough)
    n("evidence_check", make_evidence_check(deps), None, check_passthrough)
    n("expand_hop", make_expand_hop(deps), None, lambda s: {})
    n("synthesize", make_synthesize(deps), "llm_ms", synthesize_passthrough)

    g.add_edge(START, "expand")
    for branch in ("vector", "bm25", "graph"):
        g.add_edge("expand", branch)
        g.add_edge(branch, "fuse")
    g.add_edge("fuse", "rerank")
    g.add_edge("rerank", "evidence_check")
    g.add_conditional_edges("evidence_check", route_after_check, {"expand_hop": "expand_hop", "synthesize": "synthesize"})
    g.add_edge("expand_hop", "graph")  # the cycle: one more hop, then re-fuse / re-rank / re-check
    g.add_edge("synthesize", END)
    return g.compile()
