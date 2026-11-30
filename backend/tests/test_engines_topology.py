"""Topology definitions match the compiled graphs; edge toggles cut data flow."""

import pytest

from app.engines import build_engine, make_state, run_engine
from app.engines.topology import ENGINE_EDGES, TOGGLEABLE_EDGES, all_edge_ids, engine_topology
from conftest import C1, C2, C3


@pytest.mark.parametrize("engine", ["standard", "hyde", "graph"])
def test_topology_matches_compiled_graph(mini_deps, engine) -> None:
    drawn = build_engine(engine, mini_deps).get_graph()
    nodes = {n for n in drawn.nodes if not n.startswith("__")}
    edges = {(e.source, e.target) for e in drawn.edges if not e.source.startswith("__") and not e.target.startswith("__")}
    topo = engine_topology(engine)
    assert {n["id"] for n in topo["nodes"]} == nodes
    assert {(e["source"], e["target"]) for e in topo["edges"]} == edges
    assert {(e["source"], e["target"]) for e in topo["edges"] if e["conditional"]} == {
        (s, t) for e in drawn.edges if e.conditional and not e.source.startswith("__") and not e.target.startswith("__")
        for s, t in [(e.source, e.target)]}


def test_toggle_state_is_merged_and_toggleable_edges_exist() -> None:
    t = engine_topology("graph", {"bm25": False}, {"vector->fuse": False})
    assert next(n for n in t["nodes"] if n["id"] == "bm25")["enabled"] is False
    assert next(e for e in t["edges"] if e["id"] == "vector->fuse") | {} and t["cycle"] is True
    assert TOGGLEABLE_EDGES <= all_edge_ids()
    assert not engine_topology("standard")["cycle"] and ENGINE_EDGES["standard"] == [("vector", "synthesize", False)]


def run(deps, engine="graph", query="What did Alpha Authority issue?", **kw):
    kw.setdefault("rerank_mode", "none")
    return run_engine(build_engine(engine, deps), make_state(query, engine=engine, **kw))


def test_edge_expand_to_graph_off_removes_graph_hits(mini_deps) -> None:
    on = run(mini_deps, enabled_nodes={"vector": False, "bm25": False})
    off = run(mini_deps, enabled_nodes={"vector": False, "bm25": False}, enabled_edges={"expand->graph": False})
    assert on["graph_hits"] and off["graph_hits"] == []


def test_fuse_edges_exclude_lists_from_fusion(mini_deps) -> None:
    s = run(mini_deps, query="Section Gamma withholding Alpha Authority", graph_hops=3)
    assert any("graph" in h.ranks for h in s["fused"]) and any("vector" in h.ranks for h in s["fused"])
    cut = run(mini_deps, query="Section Gamma withholding Alpha Authority", graph_hops=3,
              enabled_edges={"graph->fuse": False, "bm25->fuse": False})
    assert all(set(h.ranks) == {"vector"} for h in cut["fused"])
    assert s["graph_hits"] and cut["graph_hits"]  # the lists still exist, they just never reach fusion


def test_expand_to_vector_edge_off_uses_original_query_only(mini_deps) -> None:
    s = run(mini_deps, query="Which body called AA issues circulars?", enabled_edges={"expand->vector": False})
    assert len(s["expanded_queries"]) > 1 and {h.via_query for h in s["vector_hits"]} == {"Which body called AA issues circulars?"}


def test_hyde_edge_off_ignores_passages(mini_deps) -> None:
    s = run(mini_deps, "hyde", "Section Gamma", enabled_edges={"hyde_expand->vector": False})
    assert s["hyde_passages"] and all(h.source == "vector" for h in s["vector_hits"])
