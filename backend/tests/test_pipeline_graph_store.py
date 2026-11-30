"""Tests for app.pipeline.graph_store."""

import inspect
import json

import pytest

from app.pipeline.graph_store import (
    GraphFilter, GraphStore, Neo4jGraphStore, NetworkXGraphStore, chunk_doc_id, edge_id,
)
from app.pipeline.tokenization import CanonicalRelation, NormalisedGraph


@pytest.fixture
def store() -> NetworkXGraphStore:
    """CBDT -ISSUES-> Circular -AMENDS-> S143A <-REFERS_TO- SPA9.2 ; S270B -IMPOSES_PENALTY-> S143A ; Island."""
    s = NetworkXGraphStore()
    s.add_entity("cbdt", "Central Board of Direct Taxes", "Authority", ["CBDT", "Income Tax Dept", "Tax Authority"], ["docA#p1-0-x"])
    s.add_entity("circ", "Circular SYN-CBDT-07/2025", "Circular", [], ["docA#p1-0-x", "docA#p1-9-y"])
    s.add_entity("s143a", "Section 143A of SITA", "Statute/Section", ["Section 143A"], ["docA#p1-0-x", "docB#p1-5-z"])
    s.add_entity("s270b", "Section 270B of SITA", "Statute/Section", [], ["docA#p1-9-y"])
    s.add_entity("spa92", "Clause 9.2", "Clause", [], ["docB#p1-5-z"])
    s.add_entity("island", "Orphan Ltd", "Party", [], ["docC#p1-1-q"])
    s.add_relation("cbdt", "ISSUES", "circ", ["docA#p1-0-x"])
    s.add_relation("circ", "AMENDS", "s143a", ["docA#p1-0-x"], confidence=0.9)
    s.add_relation("spa92", "REFERS_TO", "s143a", ["docB#p1-5-z"])
    s.add_relation("s270b", "IMPOSES_PENALTY", "s143a", ["docA#p1-9-y"], confidence=0.4)
    return s


def ids(items) -> set[str]:
    return {i.id for i in items}


# ------------------------------------------------------------------- writes
def test_add_entity_merges_and_relation_requires_known_nodes(store) -> None:
    store.add_entity("cbdt", "ignored", "Authority", ["the Board"], ["docZ#p1-0-a"])
    n = store.get_node("cbdt")
    assert n.name == "Central Board of Direct Taxes" and "the Board" in n.aliases and "docZ#p1-0-a" in n.chunk_ids
    with pytest.raises(KeyError):
        store.add_relation("cbdt", "ISSUES", "missing")


def test_add_relation_is_idempotent_and_merges_evidence(store) -> None:
    k1 = store.add_relation("cbdt", "ISSUES", "circ", ["docQ#p1-0-e"], confidence=0.5)
    assert k1 == edge_id("cbdt", "ISSUES", "circ")
    e = store.get_edge(k1)
    assert e.evidence_chunk_ids == ["docA#p1-0-x", "docQ#p1-0-e"] and e.confidence == 1.0  # max kept
    store.add_relation("circ", "AMENDS", "s143a", [], confidence=0.95)
    assert store.get_edge(edge_id("circ", "AMENDS", "s143a")).confidence == 0.95
    assert store.stats()["edges"] == 4
    assert store.get_node("nope") is None and store.get_edge("e_none") is None


def test_multigraph_allows_parallel_relations(store) -> None:
    store.add_relation("cbdt", "REFERS_TO", "circ")
    store.add_relation("cbdt", "ISSUES", "circ")
    assert store.to_networkx().number_of_edges("cbdt", "circ") == 2


def test_add_graph_from_normalised_graph() -> None:
    g = NormalisedGraph(
        entities=[{"entity_id": "a", "name": "A", "type": "Party", "aliases": ["Aa"], "mentions": [{"chunk_id": "d#p1-0-1", "surface": "A"}]},
                  {"entity_id": "b", "name": "B", "type": "Party", "aliases": [], "mentions": []}],
        relations=[CanonicalRelation(source_id="a", relation="ACQUIRES", target_id="b", evidence_chunk_ids=["d#p1-0-1"])])
    s = NetworkXGraphStore()
    s.add_graph(g)
    assert s.get_node("a").aliases == ["Aa"] and s.adjacency("a")[0][:2] == ("ACQUIRES", "b")
    assert s.nodes_for_chunk("d#p1-0-1") == ["a"]


# -------------------------------------------------------------------- reads
def test_adjacency_is_entity_relation_target(store) -> None:
    assert [(p, t) for p, t, _ in store.adjacency("circ")] == [("AMENDS", "s143a")]
    assert store.adjacency("s143a") == [] and store.adjacency("nope") == []


def test_neighbors_k_hops_and_hop_distances(store) -> None:
    n1 = store.neighbors(["s143a"], k_hops=1)
    assert ids(n1.nodes) == {"s143a", "circ", "spa92", "s270b"} and n1.hops["s143a"] == 0 and n1.hops["circ"] == 1
    n2 = store.neighbors(["s143a"], k_hops=2)
    assert "cbdt" in ids(n2.nodes) and n2.hops["cbdt"] == 2 and "island" not in ids(n2.nodes)
    assert store.neighbors(["s143a"], k_hops=0).edges == []
    assert store.neighbors(["nope"], k_hops=2).nodes == []


def test_neighbors_direction(store) -> None:
    assert ids(store.neighbors(["circ"], 1, direction="out").nodes) == {"circ", "s143a"}
    assert ids(store.neighbors(["circ"], 1, direction="in").nodes) == {"circ", "cbdt"}


def test_filter_blocks_nodes_edges_predicates_and_confidence(store) -> None:
    assert "circ" not in ids(store.neighbors(["s143a"], 2, flt=GraphFilter(blocked_node_ids={"circ"})).nodes)
    # blocking the only route to cbdt cuts it off even at 2 hops
    assert "cbdt" not in ids(store.neighbors(["s143a"], 2, flt=GraphFilter(blocked_node_ids={"circ"})).nodes)
    e = edge_id("circ", "AMENDS", "s143a")
    assert "circ" not in ids(store.neighbors(["s143a"], 1, flt=GraphFilter(blocked_edge_ids={e})).nodes)
    only_refs = store.neighbors(["s143a"], 1, flt=GraphFilter(predicates={"REFERS_TO"}))
    assert ids(only_refs.nodes) == {"s143a", "spa92"}
    assert "s270b" not in ids(store.neighbors(["s143a"], 1, flt=GraphFilter(min_confidence=0.5)).nodes)
    assert store.neighbors(["circ"], 1, flt=GraphFilter(blocked_node_ids={"circ"})).nodes == []  # seed blocked


def test_filter_selected_nodes_and_edges(store) -> None:
    sel = store.filter(GraphFilter(node_ids={"cbdt", "circ", "s143a"}))
    assert ids(sel.nodes) == {"cbdt", "circ", "s143a"} and len(sel.edges) == 2
    e = edge_id("cbdt", "ISSUES", "circ")
    only_edge = store.filter(GraphFilter(node_ids={"cbdt", "circ", "s143a"}, edge_ids={e}))
    assert ids(only_edge.edges) == {e} and len(only_edge.nodes) == 3
    assert ids(store.filter(GraphFilter(entity_types={"Authority", "Circular"})).nodes) == {"cbdt", "circ"}
    assert store.filter(GraphFilter(entity_types={"Authority", "Circular"})).edges[0].predicate == "ISSUES"
    assert len(store.filter(GraphFilter()).nodes) == 6


def test_subgraph_is_induced(store) -> None:
    sg = store.subgraph(["circ", "s143a", "s270b", "ghost"])
    assert ids(sg.nodes) == {"circ", "s143a", "s270b"} and {e.predicate for e in sg.edges} == {"AMENDS", "IMPOSES_PENALTY"}


def test_shortest_paths(store) -> None:
    (p,) = store.shortest_paths("cbdt", "s143a")
    assert p.nodes == ["cbdt", "circ", "s143a"] and p.length == 2 and [e.predicate for e in p.edges] == ["ISSUES", "AMENDS"]
    assert store.shortest_paths("cbdt", "island") == [] and store.shortest_paths("cbdt", "nope") == []
    assert store.shortest_paths("cbdt", "s143a", max_length=1) == []
    assert store.shortest_paths("cbdt", "cbdt")[0].length == 0
    assert store.shortest_paths("cbdt", "s143a", flt=GraphFilter(blocked_node_ids={"circ"})) == []
    # undirected reachability: spa92 -> s143a <- s270b
    assert store.shortest_paths("spa92", "s270b")[0].nodes == ["spa92", "s143a", "s270b"]


def test_find_nodes_entity_linking(store) -> None:
    assert store.find_nodes("What did the Income Tax Dept change in Section 143A?")[0] in {"cbdt", "s143a"}
    assert set(store.find_nodes("What did the Income Tax Dept change in Section 143A?")) == {"cbdt", "s143a"}
    assert store.find_nodes("nothing relevant here") == []
    assert "cbdt" not in store.find_nodes("a cbdtx thing")  # whole-phrase match only


def test_chunk_entity_mapping_resolves_graph_hits_to_chunks(store) -> None:
    support = store.chunks_for_nodes(["s143a"])
    assert set(support) == {"docA#p1-0-x", "docB#p1-5-z", "docA#p1-9-y"}
    assert list(support)[0] == "docA#p1-0-x" or support["docA#p1-0-x"] == max(support.values())
    assert store.chunks_for_nodes(["s143a"], include_edge_evidence=False) == {"docA#p1-0-x": 1, "docB#p1-5-z": 1}
    assert store.nodes_for_chunk("docA#p1-0-x") == ["cbdt", "circ", "s143a"] and store.nodes_for_chunk("zzz") == []
    assert chunk_doc_id("docA#p1-0-x") == "docA"


# ------------------------------------------------------------ export / persistence
def test_export_json_for_ui(store) -> None:
    out = store.export_json()
    assert set(out) == {"nodes", "links", "truncated"} and not out["truncated"]
    cbdt = next(n for n in out["nodes"] if n["id"] == "cbdt")
    assert {"label", "type", "aliases", "degree", "doc_ids", "community"} <= set(cbdt)
    assert cbdt["doc_ids"] == ["docA"] and cbdt["degree"] == 1
    link = next(l for l in out["links"] if l["predicate"] == "AMENDS")
    assert {"id", "source", "target", "confidence", "evidence_chunk_ids"} <= set(link)
    json.dumps(out)  # serialisable
    small = store.export_json(max_nodes=2)
    assert small["truncated"] and len(small["nodes"]) == 2
    assert all(l["source"] in {n["id"] for n in small["nodes"]} for l in small["links"])
    filtered = store.export_json(GraphFilter(entity_types={"Authority", "Circular"}))
    assert len(filtered["nodes"]) == 2 and len(filtered["links"]) == 1


def test_save_load_roundtrip(store, tmp_path) -> None:
    path = tmp_path / "sub" / "graph.json"
    store.save(path)
    loaded = NetworkXGraphStore.from_file(path)
    assert loaded.stats() == store.stats()
    assert loaded.export_json() == store.export_json()
    assert loaded.nodes_for_chunk("docA#p1-0-x") == store.nodes_for_chunk("docA#p1-0-x")
    assert loaded.get_edge(edge_id("circ", "AMENDS", "s143a")).confidence == 0.9
    store.save(path)  # overwrite is atomic and works twice
    assert not list(tmp_path.rglob("*.tmp"))


def test_stats(store) -> None:
    s = store.stats()
    assert s["nodes"] == 6 and s["edges"] == 4 and s["components"] == 2
    assert s["by_type"]["Authority"] == 1 and s["by_predicate"]["AMENDS"] == 1


# ------------------------------------------------------------------- neo4j stub
def public_methods(cls) -> set[str]:
    return {n for n, _ in inspect.getmembers(cls, inspect.isfunction) if not n.startswith("_")}


def test_neo4j_stub_has_same_interface_and_raises() -> None:
    assert issubclass(Neo4jGraphStore, GraphStore)
    assert public_methods(GraphStore) <= public_methods(Neo4jGraphStore)
    neo = Neo4jGraphStore("bolt://localhost:7687", "neo4j", "pw")
    for name in sorted(GraphStore.__abstractmethods__):
        with pytest.raises(NotImplementedError, match="stub"):
            getattr(neo, name)()
    assert "pw" not in repr(neo)
