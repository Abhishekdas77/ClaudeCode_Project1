"""Unit tests for recall, faithfulness, ER accuracy, latency, gold selection and aggregation."""

import json

import numpy as np
import pytest
from langchain_core.documents import Document

from app.evaluation.aggregate import aggregate_group, mean_n, summarize
from app.evaluation.er_accuracy import (
    GoldGraphMapper, evaluate_build, evaluate_query_er, f1, gold_entities_in_text,
)
from app.evaluation.faithfulness import (
    Claim, LexicalJudge, LLMDecomposer, LLMJudge, SentenceDecomposer, evaluate_faithfulness, strip_non_claims,
)
from app.evaluation.gold import AREAS, QTYPES, GoldFact, load_gold, select_questions
from app.evaluation.latency import describe, summarize_latency
from app.evaluation.recall import containment, match_fact, retrieval_context_recall
from conftest import C1, C2, C3, C4, ScriptedLLM

TAG1, TAG2 = "[docA · p.1 · §Para 1]", "[docA · p.2 · §Para 2]"


def doc(cid="c1", doc_id="docA", text="x", section="Para 1", sections=None) -> Document:
    return Document(page_content=text, metadata={"chunk_id": cid, "doc_id": doc_id, "section": section,
                                                 "sections": sections or [section]})


# --------------------------------------------------------------------- gold
def test_real_gold_loads_and_selection_is_stratified() -> None:
    from conftest import ROOT

    gold = load_gold(ROOT / "data/eval/gold.json")
    assert len(gold.questions) == 36 and len(gold.entities) == 56 and len(gold.unique_triples) == 49
    six = select_questions(gold.questions, 6)
    assert len(six) == len({q.qid for q in six}) == 6
    assert {q.type for q in six} == set(QTYPES) and {q.practice_area for q in six} == set(AREAS)
    assert select_questions(gold.questions, 6) == six  # deterministic
    assert [q.qid for q in select_questions(gold.questions, None)] == [q.qid for q in gold.questions]
    nine = select_questions(gold.questions, 9)
    assert {(q.type, q.practice_area) for q in nine} == {(t, a) for t in QTYPES for a in AREAS}


def test_unapproved_questions_are_dropped(tmp_path) -> None:
    data = {"questions": [{"qid": "A", "practice_area": "tax", "type": "multi_hop", "question": "q", "ground_truth_answer": "a",
                           "status": "approved"}, {"qid": "B", "practice_area": "tax", "type": "multi_hop", "question": "q",
                                                  "ground_truth_answer": "a", "status": "unreviewed"}]}
    p = tmp_path / "g.json"
    p.write_text(json.dumps(data))
    assert [q.qid for q in load_gold(p).questions] == ["A"] and len(load_gold(p, only_approved=False).questions) == 2


# ------------------------------------------------------------------- recall
FACT = GoldFact(fact="f", doc="docA", section="Para 1", evidence_quote="reduced from 2% to 1% with effect from 1 April 2026")


def test_recall_exact_fuzzy_section_and_wrong_doc() -> None:
    exact = doc(text="The rate is   REDUCED from 2% to 1% with effect from 1 April 2026.")
    assert match_fact(FACT, [exact]).match == "exact" and containment(FACT.evidence_quote, exact.page_content) == 1.0
    fuzzy = doc(text="reduced from 2% to 1% with effect from 1 April 2026x")  # tokens intact except last glue
    assert match_fact(FACT, [doc(text="rate reduced from 2% to 1% effective 1 April 2026")]).found
    assert match_fact(FACT, [doc(text="reduced from 2%")]).found is False  # 0.33 containment: below both thresholds
    cut = doc(text="rate reduced from 2% to 1% with", section="Para 1")  # quote cut by the chunk edge, right section
    assert match_fact(FACT, [cut]).match == "section"
    assert not match_fact(FACT, [doc(doc_id="docZ", text=FACT.evidence_quote)]).found  # right text, wrong document
    assert not match_fact(FACT, []).found and fuzzy


def test_recall_value_and_candidates_vs_context() -> None:
    facts = [FACT, GoldFact(fact="g", doc="docB", section="Clause 4", evidence_quote="Section Gamma sets the withholding rate")]
    ctx = [doc("c1", text=FACT.evidence_quote)]
    cand = ctx + [doc("c2", "docB", "Section Gamma sets the withholding rate.", "Clause 4")]
    assert retrieval_context_recall(facts, ctx).value == 0.5
    full = retrieval_context_recall(facts, cand)
    assert full.value == 1.0 and (full.found, full.total) == (2, 2) and full.facts[1].chunk_id == "c2"
    assert retrieval_context_recall([], ctx).value is None


def test_context_and_candidate_ids_from_state() -> None:
    from app.engines.state import Hit
    from app.evaluation.recall import candidate_chunk_ids, context_chunk_ids

    h = lambda c: Hit(chunk_id=c, score=1, source="vector", rank=1)  # noqa: E731
    state = {"context_chunk_ids": ["a"], "reranked": [h("a")], "vector_hits": [h("b")], "graph_hits": [h("c"), h("a")]}
    assert context_chunk_ids(state) == ["a"] and candidate_chunk_ids(state) == ["a", "b", "c"]
    assert context_chunk_ids({"fused": [h("z")]}) == ["z"] and context_chunk_ids({}) == []


# ------------------------------------------------------------- faithfulness
class FixedJudge:
    name = "fixed"

    def __init__(self, verdicts):
        self.verdicts, self.seen = list(verdicts), []

    def judge(self, claim, evidence):
        self.seen.append((claim, evidence))
        v = self.verdicts.pop(0)
        if isinstance(v, Exception):
            raise v
        return v, "r"


class FixedDecomposer:
    name = "fixed"

    def __init__(self, claims):
        self.claims = claims

    def decompose(self, answer):
        return self.claims


def test_faithfulness_scores_supported_partial_unsupported_uncited() -> None:
    claims = [Claim(text="c1", tags=[TAG1]), Claim(text="c2", tags=[TAG2]), Claim(text="c3", tags=[TAG1]),
              Claim(text="c4", tags=[])]
    judge = FixedJudge(["supported", "partial", "unsupported"])
    r = evaluate_faithfulness(f"a {TAG1} b {TAG2}", {TAG1: "k1", TAG2: "k2"}, {"k1": "TEXT ONE", "k2": "TEXT TWO"},
                              FixedDecomposer(claims), judge)
    assert r.value == pytest.approx((1 + 0.5 + 0 + 0) / 4) and r.strict == pytest.approx(0.25)
    assert (r.supported, r.partial, r.unsupported, r.uncited, r.n_claims) == (1, 1, 1, 1, 4)
    assert [c.verdict for c in r.claims] == ["supported", "partial", "unsupported", "uncited"]
    # the judge sees ONLY the cited chunk text
    assert judge.seen[0] == ("c1", "TEXT ONE") and judge.seen[1] == ("c2", "TEXT TWO") and len(judge.seen) == 3


def test_judge_sees_union_of_a_claims_cited_chunks_only() -> None:
    judge = FixedJudge(["supported"])
    evaluate_faithfulness("x", {TAG1: "k1", TAG2: "k2"}, {"k1": "ONE", "k2": "TWO", "k3": "NOT CITED"},
                          FixedDecomposer([Claim(text="c", tags=[TAG1, TAG2, "[ghost · p.1 · §X]"])]), judge)
    assert judge.seen[0][1] == "ONE\n\nTWO" and "NOT CITED" not in judge.seen[0][1]


def test_unknown_tag_makes_claim_uncited_and_judge_errors_are_conservative() -> None:
    r = evaluate_faithfulness("x", {TAG1: "k1"}, {"k1": "T"}, FixedDecomposer(
        [Claim(text="a", tags=["[ghost · p.1 · §X]"]), Claim(text="b", tags=[TAG1])]), FixedJudge([RuntimeError("boom")]))
    assert [c.verdict for c in r.claims] == ["uncited", "unsupported"] and r.judge_errors == 1 and r.value == 0.0


def test_no_claims_gives_none_and_citation_validity() -> None:
    r = evaluate_faithfulness("**Evidence gap:** nothing", {}, {}, SentenceDecomposer(), FixedJudge([]))
    assert r.value is None and r.n_claims == 0 and r.citation_validity is None
    r2 = evaluate_faithfulness(f"x {TAG1} y {TAG1}", {TAG1: "k1"}, {"k1": "t"}, FixedDecomposer([]), FixedJudge([]),
                               warnings=["removed citation not in retrieved set: [a]", "answer contains no valid citation"])
    assert r2.valid_citations == 2 and r2.invalid_citations == 1 and r2.citation_validity == pytest.approx(2 / 3)


def test_strip_non_claims_and_sentence_decomposer() -> None:
    answer = (f"> **Unverified:** x\n## Heading\n- The rate falls to 1% from April. {TAG1}\n"
              f"- Penalty is 100% of tax. {TAG2}\n\n## Evidence gaps\n- the annex is missing\n")
    assert "annex" not in strip_non_claims(answer) and "Heading" not in strip_non_claims(answer)
    claims = SentenceDecomposer().decompose(answer)
    assert [(c.text, c.tags) for c in claims] == [("The rate falls to 1% from April.", [TAG1]),
                                                  ("Penalty is 100% of tax.", [TAG2])]


def test_llm_decomposer_parses_json_and_falls_back() -> None:
    good = LLMDecomposer(ScriptedLLM(lambda m: 'Sure: [{"claim": "Rate is 1%", "citations": ["' + TAG1 + '"]}, {"claim": ""}]'))
    assert [(c.text, c.tags) for c in good.decompose(f"Rate is 1% {TAG1}.")] == [("Rate is 1%", [TAG1])]
    bad = LLMDecomposer(ScriptedLLM(lambda m: "not json"))
    out = bad.decompose(f"- The rate is one percent here. {TAG1}")
    assert bad.fallbacks == 1 and out[0].tags == [TAG1]
    assert LLMDecomposer(ScriptedLLM()).decompose("## Evidence gaps\n- none") == []


def test_llm_judge_parsing_and_retry() -> None:
    seq = iter(["garbage", '```json\n{"verdict": "Partial", "reason": "half"}\n```'])
    j = LLMJudge(ScriptedLLM(lambda m: next(seq)))
    assert j.judge("claim", "evidence") == ("partial", "half")
    with pytest.raises(Exception, match="unparseable"):
        LLMJudge(ScriptedLLM(lambda m: '{"verdict": "maybe"}'), retries=0).judge("c", "e")
    llm = ScriptedLLM(lambda m: '{"verdict": "supported", "reason": "ok"}')
    LLMJudge(llm).judge("the claim", "the evidence")
    assert "the evidence" in llm.calls[0][1].content and "the claim" in llm.calls[0][1].content


def test_lexical_proxy_judge_thresholds() -> None:
    j = LexicalJudge()
    ev = "Penalty equals 100% of the tax not deducted under Section 143A"
    assert j.judge("penalty is 100% of the tax not deducted", ev)[0] == "supported"
    assert j.judge("penalty is 100% of tax and interest accrues monthly", ev)[0] == "partial"
    assert j.judge("completely unrelated statement about banks", ev)[0] == "unsupported"


# ------------------------------------------------------------------ ER accuracy
def test_mapper_maps_gold_entities_by_alias_and_never_by_bare_section() -> None:
    from app.evaluation.gold import GoldSet
    from app.pipeline.graph_store import NetworkXGraphStore

    g = NetworkXGraphStore()
    g.add_entity("n12a", "Section 12 of SPMLA", "Statute/Section", ["Section 12"], [])
    g.add_entity("n12b", "Section 12 of SITA", "Statute/Section", [], [])
    gold = GoldSet.model_validate({"entities": {
        "spmla12": {"name": "SPMLA Section 12", "type": "Section", "aliases": ["Section 12"]},
        "sita12": {"name": "SITA Section 12", "type": "Section", "aliases": []}}, "questions": []})
    m = GoldGraphMapper(g, gold)
    assert m.to_nodes["sita12"] == {"n12b"} and m.to_nodes["spmla12"] == {"n12a"}  # bare alias did not leak to SITA


def test_build_er_on_mini_graph(mini_deps, mini_gold) -> None:
    b = evaluate_build(mini_deps.graph, mini_gold)
    # alpha (name + AA alias) resolves; 'the Alpha body' and Ghost do not exist in the graph
    assert "ghost" in b.unresolved_entities and "alpha" not in b.unresolved_entities
    assert b.gold_triples == 4 and b.correct_triples == 3  # alpha-ISSUES-beta, beta-AMENDS-gamma, delta-REFERS_TO-gamma; ghost fails
    by = {(t.source, t.predicate): t for t in b.triples}
    assert by[("alpha", "ISSUES")].correct and by[("beta", "AMENDS")].correct
    assert by[("delta", "REFERS_TO")].correct and not by[("ghost", "ISSUES")].correct
    assert "not in graph" in by[("ghost", "ISSUES")].reason


def test_build_er_precision_recall_f1_hand_computed(mini_deps, mini_gold) -> None:
    b = evaluate_build(mini_deps.graph, mini_gold)
    assert b.triple_recall == pytest.approx(3 / 4)  # 3 of the 4 unique gold triples are in the graph
    # built edges between gold-mapped nodes: X->CIRC, CIRC->SEC, DELTA->SEC; all three are gold triples
    assert (b.considered_edges, b.correct_edges) == (3, 3) and b.triple_precision == 1.0
    assert b.triple_f1 == pytest.approx(2 * 1.0 * 0.75 / 1.75)
    assert f1(None, 1.0) is None and f1(0.0, 0.0) == 0.0
    # extra non-gold edge lowers precision
    mini_deps.graph.add_relation("X", "REFERS_TO", "SEC", [C1])
    b2 = evaluate_build(mini_deps.graph, mini_gold)
    assert (b2.considered_edges, b2.correct_edges) == (4, 3) and b2.triple_precision == pytest.approx(0.75)


def test_entity_resolution_accuracy_counts_surface_links(mini_deps, mini_gold) -> None:
    b = evaluate_build(mini_deps.graph, mini_gold)
    # surfaces: alpha(3: name, AA, 'the Alpha body') beta(1) gamma(1) delta(1) ghost(1) = 7; correct: name, AA, beta, gamma, delta = 5
    assert (b.links_correct, b.links_total) == (5, 7) and b.entity_resolution_accuracy == pytest.approx(5 / 7)


def test_over_merging_distinct_gold_entities_is_penalised(mini_gold) -> None:
    from app.pipeline.graph_store import NetworkXGraphStore

    g = NetworkXGraphStore()
    g.add_entity("m", "Circular Beta", "Circular", ["Section Gamma"], [])  # wrongly merged entity
    b = evaluate_build(g, mini_gold)
    assert {"beta", "gamma"} <= set(b.over_merged_entities) and b.links_correct == 0


def test_query_time_linking_and_triple_coverage(mini_deps, mini_gold) -> None:
    m = GoldGraphMapper(mini_deps.graph, mini_gold)
    q2 = mini_gold.questions[1]  # "...circular from AA amend..." -> alpha expected via alias AA
    assert gold_entities_in_text(q2.question, mini_gold) == {"alpha"}
    r = evaluate_query_er(q2, ["X"], mini_deps.graph, mini_gold, m, hops=2)
    assert (r.precision, r.recall, r.f1) == (1.0, 1.0, 1.0) and r.predicted == ["alpha"]
    # 2 hops from X reach CIRC and SEC, so beta-AMENDS-gamma is covered; delta (3 hops) and ghost (absent) are not
    assert r.triples_total == 3 and r.triples_covered == 1 and r.triple_coverage == pytest.approx(1 / 3)
    assert evaluate_query_er(q2, ["X"], mini_deps.graph, mini_gold, m, hops=3).triples_covered == 2
    assert evaluate_query_er(q2, ["X"], mini_deps.graph, mini_gold, m, hops=1).triples_covered == 0
    miss = evaluate_query_er(q2, [], mini_deps.graph, mini_gold, m, hops=2)
    assert miss.recall == 0.0 and miss.precision == 0.0 and miss.f1 == 0.0 and miss.triples_covered == 0
    wrong = evaluate_query_er(q2, ["SEC"], mini_deps.graph, mini_gold, m, hops=0)
    assert wrong.precision == 0.0 and wrong.recall == 0.0
    assert evaluate_query_er(mini_gold.questions[2], ["X"], mini_deps.graph, mini_gold, m, 2) is None  # no gold entity in text


# ------------------------------------------------------------------ latency
def test_latency_percentiles_match_numpy_and_breakdown() -> None:
    totals = [100.0, 200.0, 300.0, 400.0, 1000.0]
    s = describe(totals)
    assert (s.n, s.mean, s.p50, s.min, s.max) == (5, 400.0, 300.0, 100.0, 1000.0)
    assert s.p95 == pytest.approx(np.percentile(totals, 95)) == pytest.approx(880.0)
    assert describe([]) is None
    rows = [{"total_ms": 100, "retrieval_ms": 60, "graph_traversal_ms": 10, "llm_ms": 25, "other_ms": 5},
            {"total_ms": 300, "retrieval_ms": 100, "graph_traversal_ms": 50, "llm_ms": 140, "other_ms": 10}]
    lat = summarize_latency(rows)
    assert lat.n == 2 and lat.total.mean == 200 and lat.buckets["retrieval_ms"].mean == 80
    assert lat.share["retrieval_ms"] == pytest.approx(0.4) and lat.share["llm_ms"] == pytest.approx(82.5 / 200)
    assert summarize_latency([]).total is None


# ---------------------------------------------------------------- aggregation
def row(engine, qid, qtype, area, recall, faith=None, total=100.0, **kw):
    return {"engine": engine, "qid": qid, "type": qtype, "area": area, "recall": recall, "faithfulness": faith,
            "timings": {"total_ms": total, "retrieval_ms": total / 2, "graph_traversal_ms": 0.0, "llm_ms": total / 4,
                        "other_ms": total / 4}, **kw}


def test_aggregation_by_engine_type_and_area() -> None:
    rows = [row("standard", "a", "simple_keyword", "tax", 1.0, 0.8, 100), row("standard", "b", "multi_hop", "tax", 0.5, None, 300),
            row("graph", "a", "simple_keyword", "tax", 1.0, 1.0, 200, er_link_f1=0.5),
            row("graph", "b", "multi_hop", "deal", 1.0, 0.6, 400, er_link_f1=1.0),
            {"engine": "graph", "qid": "c", "type": "multi_hop", "area": "deal", "error": "boom"}]
    agg = summarize(rows)
    std = agg["overall"]["standard"]
    assert std["recall"] == {"mean": 0.75, "n": 2} and std["faithfulness"] == {"mean": 0.8, "n": 1}
    assert std["latency"]["total"]["mean"] == 200 and std["er_link_f1"] is None
    g = agg["overall"]["graph"]
    assert g["n_questions"] == 3 and g["n_failed"] == 1 and g["er_link_f1"] == {"mean": 0.75, "n": 2}
    assert agg["by_type"]["multi_hop"]["standard"]["recall"]["mean"] == 0.5
    assert set(agg["by_area"]) == {"tax", "deal"} and agg["by_area"]["deal"]["graph"]["recall"]["n"] == 1
    assert mean_n([None, None]) is None and aggregate_group([])["recall"] is None
