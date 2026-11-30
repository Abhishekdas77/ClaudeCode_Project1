"""Graph logic tests: RRF, hop expansion, toggling, filters, loop, timings, events (fake LLM/embeddings)."""

from fractions import Fraction

import pytest

from app.config import Hyperparams
from app.engines import build_engine, make_state, run_engine
from app.engines.fusion import rrf
from app.engines.retrieval import fuse_passthrough, route_after_check
from app.engines.state import Hit, merge_sum
from conftest import C1, C2, C3, C4, C5

QUERY = "What did Alpha Authority issue?"


def hit(cid: str, rank: int = 1, source: str = "vector") -> Hit:
    return Hit(chunk_id=cid, score=1.0, source=source, rank=rank)  # type: ignore[arg-type]


def run(deps, engine="graph", query=QUERY, **overrides):
    overrides.setdefault("rerank_mode", "none")
    state = make_state(query, engine=engine, **overrides)
    return run_engine(build_engine(engine, deps), state)


def ids(hits) -> list[str]:
    return [h.chunk_id for h in hits]


# ---------------------------------------------------------------------- RRF
def test_rrf_matches_hand_computed_example() -> None:
    bm25 = [hit("A", 1, "bm25"), hit("B", 2, "bm25"), hit("C", 3, "bm25")]
    vector = [hit("B"), hit("A", 2), hit("D", 3)]
    graph = [hit("C", 1, "graph"), hit("B", 2, "graph")]
    fused = rrf({"bm25": bm25, "vector": vector, "graph": graph}, alpha=60)
    expected = {
        "A": Fraction(1, 61) + Fraction(1, 62),                       # bm25 rank1 + vector rank2
        "B": Fraction(1, 62) + Fraction(1, 61) + Fraction(1, 62),     # bm25 r2 + vector r1 + graph r2
        "C": Fraction(1, 63) + Fraction(1, 61),                       # bm25 r3 + graph r1
        "D": Fraction(1, 63),                                         # vector r3
    }
    got = {h.chunk_id: h.score for h in fused}
    assert got == pytest.approx({k: float(v) for k, v in expected.items()}, rel=1e-12)
    assert ids(fused) == ["B", "A", "C", "D"] and [h.rank for h in fused] == [1, 2, 3, 4]
    assert fused[0].ranks == {"bm25": 2, "vector": 1, "graph": 2} and fused[3].ranks == {"vector": 3}
    assert round(got["B"], 6) == round(2 / 62 + 1 / 61, 6)


def test_rrf_alpha_ignores_stored_scores_and_handles_edges() -> None:
    a = [Hit(chunk_id="A", score=0.01, source="vector", rank=9), Hit(chunk_id="B", score=99, source="vector", rank=1)]
    assert ids(rrf({"v": a}, alpha=60)) == ["A", "B"]  # list position, not stored score/rank
    assert rrf({"v": a}, alpha=1)[0].score == pytest.approx(1 / 2)
    assert rrf({}, 60) == [] and rrf({"v": []}, 60) == []
    assert len(rrf({"v": a}, 60, limit=1)) == 1
    dup = [hit("A"), hit("A"), hit("B")]
    f = rrf({"v": dup})
    assert f[0].score == pytest.approx(1 / 61) and f[1].ranks == {"v": 2}  # duplicates counted once


def test_fusion_node_uses_configured_alpha(mini_deps) -> None:
    s = run(mini_deps, enabled_nodes={"expand": False, "bm25": False, "graph": False, "rerank": False},
            hyperparams=Hyperparams(rrf_alpha=1))
    assert s["fused"][0].score == pytest.approx(1 / 2) and s["fused"][0].source == "fused"


# ------------------------------------------------------------ graph hop search
@pytest.mark.parametrize("hops,expected", [(1, {C1, C2}), (2, {C1, C2, C3}), (3, {C1, C2, C3, C4})])
def test_graph_hop_expansion_resolves_to_chunks(mini_deps, hops, expected) -> None:
    s = run(mini_deps, graph_hops=hops, max_iterations=0,
            enabled_nodes={"vector": False, "bm25": False, "evidence_check": False})
    assert {h.chunk_id for h in s["graph_hits"]} == expected
    assert s["linked_entities"] == ["X"] and C5 not in ids(s["graph_hits"])
    assert ids(s["graph_hits"])[0] == C1  # closest evidence first
    assert s["fused"] and {h.chunk_id for h in s["fused"]} == expected


def test_graph_path_is_reported_for_far_hits(mini_deps) -> None:
    s = run(mini_deps, graph_hops=3, enabled_nodes={"vector": False, "bm25": False})
    paths = {h.chunk_id: h.graph_path for h in s["graph_hits"]}
    assert paths[C3] == ["X", "CIRC", "SEC"] and paths[C4][0] == "X" and paths[C4][-1] == "DELTA"


def test_entity_linking_and_query_expansion(mini_deps) -> None:
    s = run(mini_deps, query="Which body called AA issues circulars?")
    assert s["linked_entities"] == ["X"]
    assert s["expanded_queries"][0].startswith("Which body") and any("Alpha Authority" in q for q in s["expanded_queries"])
    none = run(mini_deps, query="Who retains records?")
    assert none["linked_entities"] == [] and none["graph_hits"] == [] and none["expanded_queries"] == ["Who retains records?"]


# ------------------------------------------------------------- hybrid / fusion
def test_hybrid_search_combines_three_lists(mini_deps) -> None:
    s = run(mini_deps, query="Section Gamma withholding rate Alpha Authority", graph_hops=2, max_iterations=0)
    assert s["vector_hits"] and s["bm25_hits"] and s["graph_hits"]
    fused = {h.chunk_id: h for h in s["fused"]}
    both = set(ids(s["vector_hits"])) & set(ids(s["bm25_hits"])) & set(ids(s["graph_hits"]))
    assert both and all(len(fused[c].ranks) == 3 for c in both)
    assert ids(s["fused"])[0] in both  # chunk found by all three lists is on top
    assert s["reranked"] and len(s["reranked"]) <= 5


# ------------------------------------------------------------------ the cycle
def test_cyclic_edge_expands_one_hop_until_evidence_sufficient(mini_deps) -> None:
    s = run(mini_deps, graph_hops=1, max_iterations=3, min_evidence_chunks=4, rerank_top_n=10,
            enabled_nodes={"vector": False, "bm25": False})
    assert s["iteration"] == 2 and s["graph_hops"] == 3 and s["evidence_ok"] is True
    assert {h.chunk_id for h in s["reranked"]} == {C1, C2, C3, C4}
    names = [e["node"] for e in s["events"] if e["status"] != "started"]
    assert names.count("graph") == 3 and names.count("evidence_check") == 3 and names.count("expand_hop") == 2
    assert names.count("synthesize") == 1 and names.index("synthesize") == len(names) - 1


def test_max_iterations_caps_the_loop(mini_deps) -> None:
    s = run(mini_deps, graph_hops=1, max_iterations=1, min_evidence_chunks=99, rerank_top_n=10,
            enabled_nodes={"vector": False, "bm25": False})
    assert s["iteration"] == 1 and s["graph_hops"] == 2 and s["evidence_ok"] is False
    assert s["answer"]  # still synthesises from what it has
    zero = run(mini_deps, graph_hops=1, max_iterations=0, min_evidence_chunks=99, enabled_nodes={"vector": False, "bm25": False})
    assert zero["iteration"] == 0 and zero["graph_hops"] == 1


def test_cutting_the_cyclic_edge_stops_extra_hops_but_keeps_everything_else(mini_deps) -> None:
    on = run(mini_deps, graph_hops=1, max_iterations=3, min_evidence_chunks=4, rerank_top_n=10, enabled_nodes={"vector": False, "bm25": False})
    assert on["iteration"] == 2
    off = run(mini_deps, graph_hops=1, max_iterations=3, min_evidence_chunks=4, rerank_top_n=10, enabled_nodes={"vector": False, "bm25": False},
              enabled_edges={"evidence_check->expand_hop": False})
    assert off["iteration"] == 0 and off["graph_hops"] == 1 and off["answer"]
    names = [e["node"] for e in off["events"] if e["status"] != "started"]
    assert "expand_hop" not in names and names.count("graph") == 1


def test_no_loop_when_evidence_is_sufficient_or_no_entities(mini_deps) -> None:
    ok = run(mini_deps, graph_hops=2, min_evidence_chunks=2)
    assert ok["iteration"] == 0 and ok["evidence_ok"]
    none = run(mini_deps, query="Who retains records?", min_evidence_chunks=99)
    assert none["iteration"] == 0 and not none["evidence_ok"]  # nothing to expand from


def test_route_function_respects_toggles_and_cap() -> None:
    base = {"evidence_ok": False, "linked_entities": ["X"], "iteration": 0, "max_iterations": 2, "enabled_nodes": {}}
    assert route_after_check(base) == "expand_hop"
    assert route_after_check({**base, "iteration": 2}) == "synthesize"
    assert route_after_check({**base, "enabled_nodes": {"expand_hop": False}}) == "synthesize"
    assert route_after_check({**base, "enabled_edges": {"evidence_check->expand_hop": False}}) == "synthesize"
    assert route_after_check({**base, "enabled_edges": {"evidence_check->expand_hop": True}}) == "expand_hop"
    assert route_after_check({**base, "enabled_nodes": {"graph": False}}) == "synthesize"
    assert route_after_check({**base, "evidence_ok": True}) == "synthesize"
    assert route_after_check({**base, "linked_entities": []}) == "synthesize"


# --------------------------------------------------------------- toggling nodes
@pytest.mark.parametrize("node,key,empty", [("vector", "vector_hits", []), ("bm25", "bm25_hits", []), ("graph", "graph_hits", [])])
def test_disabled_retrieval_node_is_passthrough(mini_deps, node, key, empty) -> None:
    s = run(mini_deps, enabled_nodes={node: False})
    ev = {e["node"]: e for e in s["events"] if e["status"] != "started"}
    assert ev[node]["status"] == "skipped" and ev[node]["enabled"] is False
    assert s[key] == empty and s["answer"]  # the rest of the pipeline still runs
    assert f"node:{node}" in s["timings"]


def test_disabled_expand_fuse_rerank_check(mini_deps) -> None:
    s = run(mini_deps, enabled_nodes={"expand": False, "fuse": False, "rerank": False, "evidence_check": False})
    status = {e["node"]: e["status"] for e in s["events"] if e["status"] != "started"}
    assert all(status[n] == "skipped" for n in ("expand", "fuse", "rerank", "evidence_check"))
    assert s["expanded_queries"] == [QUERY]
    assert ids(s["fused"]) == list(dict.fromkeys(ids(s["vector_hits"]) + ids(s["graph_hits"]) + ids(s["bm25_hits"])))[:20]
    assert ids(s["reranked"]) == ids(s["fused"])[:5] and s["evidence_reason"] == "check disabled"


def test_fuse_passthrough_priority_concat() -> None:
    out = fuse_passthrough({"vector_hits": [hit("A")], "graph_hits": [hit("B", source="graph"), hit("A", source="graph")],
                            "bm25_hits": [hit("C", source="bm25")]})  # type: ignore[arg-type]
    assert ids(out["fused"]) == ["A", "B", "C"] and [h.rank for h in out["fused"]] == [1, 2, 3]


def test_disabled_synthesis_returns_retrieval_only(mini_deps) -> None:
    s = run(mini_deps, enabled_nodes={"synthesize": False})
    assert s["answer"] == "" and s["citations"] == [] and s["reranked"] and mini_deps.llm.synth_calls == []
    assert any("retrieval-only" in g for g in s["gaps"])


def test_everything_disabled_yields_gap_disclosure_without_llm(mini_deps) -> None:
    s = run(mini_deps, enabled_nodes={"vector": False, "bm25": False, "graph": False})
    assert "Evidence gap" in s["answer"] and s["citations"] == [] and s["gaps"] and mini_deps.llm.calls == []


# -------------------------------------------------- KG canvas selection filters
def test_selected_nodes_restrict_entity_linking_and_traversal(mini_deps) -> None:
    only_other = run(mini_deps, selected_node_ids=["SEC", "DELTA"], enabled_nodes={"vector": False, "bm25": False})
    assert only_other["linked_entities"] == [] and only_other["graph_hits"] == []  # X not selected -> no seeds
    s = run(mini_deps, selected_node_ids=["X", "CIRC"], graph_hops=3, max_iterations=0,
            enabled_nodes={"vector": False, "bm25": False})
    assert {h.chunk_id for h in s["graph_hits"]} == {C1, C2}  # cannot walk through unselected SEC


def test_selected_edges_restrict_which_relations_are_followed(mini_deps) -> None:
    from app.pipeline.graph_store import edge_id

    keep = edge_id("X", "ISSUES", "CIRC")
    s = run(mini_deps, selected_node_ids=["X", "CIRC", "SEC"], selected_edge_ids=[keep], graph_hops=3,
            max_iterations=0, enabled_nodes={"vector": False, "bm25": False})
    assert {h.chunk_id for h in s["graph_hits"]} == {C1, C2}  # CIRC->SEC edge not selected
    both = run(mini_deps, selected_node_ids=["X", "CIRC", "SEC"], selected_edge_ids=[keep, edge_id("CIRC", "AMENDS", "SEC")],
               graph_hops=3, max_iterations=0, enabled_nodes={"vector": False, "bm25": False})
    assert C3 in {h.chunk_id for h in both["graph_hits"]}
    empty = run(mini_deps, selected_node_ids=[], selected_edge_ids=[], graph_hops=2, enabled_nodes={"vector": False, "bm25": False})
    assert C3 in {h.chunk_id for h in empty["graph_hits"]}  # empty selection = no restriction


def test_area_and_doc_filters_apply_to_all_retrieval_lists(mini_deps) -> None:
    s = run(mini_deps, area_filter=["deal"], graph_hops=3, query="Alpha Authority Section Gamma indemnifies")
    for key in ("vector_hits", "bm25_hits", "graph_hits"):
        assert all(h.chunk_id in (C3, C4) for h in s[key]), key
    d = run(mini_deps, doc_filter=["docA"], graph_hops=3)
    assert {h.chunk_id for h in d["fused"]} <= {C1, C2}


# ----------------------------------------------------------- rerank backends
class FakeCrossEncoder:
    def __init__(self):
        self.pairs = []

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        self.pairs.extend(pairs)
        return [float("Section Gamma" in t) + (0.5 if "withholding" in t else 0) for _, t in pairs]


def test_cross_encoder_rerank_reorders_and_truncates(mini_deps) -> None:
    from app.engines.reranking import CrossEncoderReranker

    model = FakeCrossEncoder()
    mini_deps.reranker = CrossEncoderReranker(model=model)
    s = run(mini_deps, rerank_mode="cross_encoder", rerank_top_n=2, graph_hops=3, query="Alpha Authority Section Gamma")
    assert ids(s["reranked"])[0] == C3 and len(s["reranked"]) == 2 and [h.rank for h in s["reranked"]] == [1, 2]
    assert s["reranked"][0].score == 1.5 and model.pairs and model.pairs[0][0] == "Alpha Authority Section Gamma"


def test_llm_reranker_orders_by_llm_answer_and_counts_llm_time(mini_deps) -> None:
    from app.engines.reranking import LLMReranker

    base = mini_deps.llm.handler
    mini_deps.llm.handler = lambda m: "[2,1]" if "rank passages" in m[0].content else base(m)
    mini_deps.reranker = LLMReranker(mini_deps.llm)
    s = run(mini_deps, rerank_mode="llm", rerank_top_n=3, enabled_nodes={"bm25": False, "graph": False})
    assert len(ids(s["reranked"])) == 3 and s["reranked"][0].chunk_id == s["fused"][1].chunk_id
    assert s["timings"]["llm_ms"] > 0


def test_llm_reranker_parse_failure_keeps_input_order() -> None:
    from conftest import ScriptedLLM
    from app.engines.reranking import LLMReranker

    r = LLMReranker(ScriptedLLM(lambda m: "no idea"))
    assert [c for c, _ in r.rerank("q", [("a", "x"), ("b", "y")], 5)] == ["a", "b"]
    assert r.rerank("q", [], 3) == []
    r2 = LLMReranker(ScriptedLLM(lambda m: "[9, 2, 2]"))
    assert [c for c, _ in r2.rerank("q", [("a", "x"), ("b", "y"), ("c", "z")], 3)] == ["b", "a", "c"]


def test_missing_reranker_falls_back_and_reports(mini_deps) -> None:
    s = run(mini_deps, rerank_mode="cross_encoder")
    assert s["reranked"] and any("no reranker configured" in e for e in s["errors"])
    assert not any("reranker" in e for e in run(mini_deps, rerank_mode="none")["errors"])


# ----------------------------------------------------- timings and events
def test_timings_have_required_buckets(mini_deps) -> None:
    s = run(mini_deps, graph_hops=2)
    t = s["timings"]
    for k in ("retrieval_ms", "graph_traversal_ms", "llm_ms", "total_ms", "other_ms"):
        assert k in t and t[k] >= 0, k
    assert t["retrieval_ms"] > 0 and t["graph_traversal_ms"] > 0 and t["llm_ms"] >= 0 and t["total_ms"] > 0
    assert {"node:expand", "node:vector", "node:bm25", "node:graph", "node:fuse", "node:rerank", "node:synthesize"} <= set(t)
    assert t["total_ms"] >= t["node:synthesize"]


def test_llm_time_is_attributed_to_llm_ms(mini_deps) -> None:
    import time

    base = mini_deps.llm.handler

    def slow(m):
        time.sleep(0.05)
        return base(m)

    mini_deps.llm.handler = slow
    s = run(mini_deps, engine="standard")
    assert s["timings"]["llm_ms"] >= 45 and s["timings"]["graph_traversal_ms"] == 0


def test_events_carry_name_status_duration_and_io_summary(mini_deps) -> None:
    s = run(mini_deps)
    finished = [e for e in s["events"]]
    assert {e["status"] for e in finished} == {"ok"} and finished[0]["node"] == "expand"
    for e in finished:
        assert {"node", "status", "duration_ms", "input", "output", "engine", "run_id", "ts", "enabled"} <= set(e)
        assert e["duration_ms"] >= 0
    streamed = mini_deps.sink_events
    assert {e["status"] for e in streamed} == {"started", "ok"}
    assert [e["node"] for e in streamed if e["status"] == "started"].count("synthesize") == 1
    vec = next(e for e in finished if e["node"] == "vector")
    assert vec["output"]["vector_hits"]["n"] > 0 and "top" in vec["output"]["vector_hits"]
    assert next(e for e in finished if e["node"] == "expand")["output"]["linked_entities"] == ["X"]


def test_node_error_is_contained_and_reported(mini_deps) -> None:
    mini_deps.bm25.search = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index offline"))
    s = run(mini_deps)
    ev = next(e for e in s["events"] if e["node"] == "bm25")
    assert ev["status"] == "error" and "index offline" in ev["error"] and s["bm25_hits"] == []
    assert any("bm25" in e for e in s["errors"]) and s["answer"]  # run completed


def test_merge_sum_reducer() -> None:
    assert merge_sum({"a": 1.0}, {"a": 2.0, "b": 3.0}) == {"a": 3.0, "b": 3.0} and merge_sum(None, None) == {}
