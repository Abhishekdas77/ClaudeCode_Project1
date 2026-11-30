"""Static DAG definitions of the three engines (for Tab 3) + which elements are toggleable.

``tests/test_engines_topology.py`` asserts these match the compiled LangGraphs, so the UI never drifts.
"""

from __future__ import annotations

from typing import Any

NODE_INFO: dict[str, dict[str, str]] = {
    "expand": {"label": "Query Expansion", "kind": "retrieval"},
    "hyde_expand": {"label": "HyDE passages", "kind": "retrieval"},
    "vector": {"label": "Vector search", "kind": "retrieval"},
    "bm25": {"label": "BM25 search", "kind": "retrieval"},
    "graph": {"label": "Graph traversal", "kind": "retrieval"},
    "fuse": {"label": "RRF Fusion", "kind": "fusion"},
    "rerank": {"label": "Rerank", "kind": "rerank"},
    "evidence_check": {"label": "Evidence check", "kind": "control"},
    "expand_hop": {"label": "Expand +1 hop", "kind": "control"},
    "synthesize": {"label": "Synthesis", "kind": "generation"},
}
# edges that cut data flow when disabled (see retrieval.py); other edges can only be bypassed via node toggles
TOGGLEABLE_EDGES = {"expand->vector", "expand->bm25", "expand->graph", "vector->fuse", "bm25->fuse",
                    "graph->fuse", "hyde_expand->vector",
                    "evidence_check->expand_hop"}  # the conditional cycle: off = never take an extra hop

ENGINE_EDGES: dict[str, list[tuple[str, str, bool]]] = {  # (source, target, conditional)
    "standard": [("vector", "synthesize", False)],
    "hyde": [("hyde_expand", "vector", False), ("vector", "synthesize", False)],
    "graph": [("expand", "vector", False), ("expand", "bm25", False), ("expand", "graph", False),
              ("vector", "fuse", False), ("bm25", "fuse", False), ("graph", "fuse", False),
              ("fuse", "rerank", False), ("rerank", "evidence_check", False),
              ("evidence_check", "expand_hop", True), ("evidence_check", "synthesize", True),
              ("expand_hop", "graph", False)],
}
ENGINE_ENTRY = {"standard": "vector", "hyde": "hyde_expand", "graph": "expand"}


def engine_topology(engine: str, enabled_nodes: dict[str, bool] | None = None,
                    enabled_edges: dict[str, bool] | None = None) -> dict[str, Any]:
    """DAG for ``engine`` with current toggle state merged in."""
    nodes_on, edges_on = enabled_nodes or {}, enabled_edges or {}
    edges = ENGINE_EDGES[engine]
    names = list(dict.fromkeys([ENGINE_ENTRY[engine], *[n for s, t, _ in edges for n in (s, t)]]))
    return {
        "engine": engine, "entry": ENGINE_ENTRY[engine], "cycle": engine == "graph",
        "nodes": [{"id": n, **NODE_INFO[n], "enabled": nodes_on.get(n, True)} for n in names],
        "edges": [{"id": f"{s}->{t}", "source": s, "target": t, "conditional": c,
                   "toggleable": f"{s}->{t}" in TOGGLEABLE_EDGES, "enabled": edges_on.get(f"{s}->{t}", True)}
                  for s, t, c in edges],
    }


def all_node_ids() -> set[str]:
    return set(NODE_INFO)


def all_edge_ids() -> set[str]:
    return {f"{s}->{t}" for edges in ENGINE_EDGES.values() for s, t, _ in edges}
