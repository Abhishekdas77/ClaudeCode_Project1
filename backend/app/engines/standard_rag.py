"""Engine 1: standard RAG - embed query -> vector top-K -> synthesis."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.engines.retrieval import make_vector
from app.engines.runtime import EngineDeps, make_node
from app.engines.state import RAGState
from app.engines.synthesis import make_synthesize, synthesize_passthrough


def build_standard_rag(deps: EngineDeps):
    """Compile the standard-RAG graph."""
    g = StateGraph(RAGState)
    g.add_node("vector", make_node("vector", make_vector(deps, candidates=False), deps, bucket="retrieval_ms",
                                   passthrough=lambda s: {"vector_hits": []}))
    g.add_node("synthesize", make_node("synthesize", make_synthesize(deps), deps, bucket="llm_ms",
                                       passthrough=synthesize_passthrough))
    g.add_edge(START, "vector")
    g.add_edge("vector", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()
