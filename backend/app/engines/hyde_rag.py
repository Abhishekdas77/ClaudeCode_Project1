"""Engine 2: Multi-HyDE RAG - N hypothetical passages (distinct angles) -> embed -> retrieve -> merge -> synthesis."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.engines.retrieval import hyde_passthrough, make_hyde_expand, make_vector
from app.engines.runtime import EngineDeps, make_node
from app.engines.state import RAGState
from app.engines.synthesis import make_synthesize, synthesize_passthrough


def build_hyde_rag(deps: EngineDeps):
    """Compile the HyDE graph. With ``hyde_expand`` disabled it degrades to standard RAG."""
    g = StateGraph(RAGState)
    g.add_node("hyde_expand", make_node("hyde_expand", make_hyde_expand(deps), deps, bucket="llm_ms",
                                        passthrough=hyde_passthrough))
    g.add_node("vector", make_node("vector", make_vector(deps, candidates=False), deps, bucket="retrieval_ms",
                                   passthrough=lambda s: {"vector_hits": []}))
    g.add_node("synthesize", make_node("synthesize", make_synthesize(deps), deps, bucket="llm_ms",
                                       passthrough=synthesize_passthrough))
    g.add_edge(START, "hyde_expand")
    g.add_edge("hyde_expand", "vector")
    g.add_edge("vector", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()
