"""The three RAG engines (standard, HyDE, graph) as LangGraph StateGraphs.

They share the state schema (:mod:`app.engines.state`), the CO-STAR + guardrail prompt, the
LLM and the synthesis node; only the retrieval part differs.
"""

from app.engines.runtime import EngineDeps, run_engine  # noqa: F401
from app.engines.state import RAGState, make_state  # noqa: F401


def build_engine(name: str, deps: EngineDeps):
    """Compile the engine ``name`` (``standard`` | ``hyde`` | ``graph``)."""
    from app.engines.graph_rag import build_graph_rag
    from app.engines.hyde_rag import build_hyde_rag
    from app.engines.standard_rag import build_standard_rag

    builders = {"standard": build_standard_rag, "hyde": build_hyde_rag, "graph": build_graph_rag}
    if name not in builders:
        raise ValueError(f"unknown engine {name!r}; choose from {sorted(builders)}")
    return builders[name](deps)
