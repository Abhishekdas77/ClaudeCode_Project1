"""Synthesis validation, HyDE and standard engines (fake LLM / embeddings)."""

import re

import pytest
from langchain_core.documents import Document

from app.config import Hyperparams
from app.engines import build_engine, make_state, run_engine
from app.engines.retrieval import HYDE_ANGLES
from app.engines.synthesis import (
    NO_EVIDENCE_ANSWER, build_context, citation_tag, extract_gaps, validate_citations,
)
from conftest import C1, C2, C3, C4, ScriptedLLM

TAG1 = "[docA · p.1 · §Para 1]"
TAG2 = "[docA · p.2 · §Para 2]"


def run(deps, engine, query="What did Alpha Authority issue?", **kw):
    kw.setdefault("rerank_mode", "none")
    return run_engine(build_engine(engine, deps), make_state(query, engine=engine, **kw))


# ------------------------------------------------------- citation validation
def chunk(cid: str, doc="docA", page=1, section="Para 1") -> Document:
    return Document(page_content=f"text of {cid}", metadata={"chunk_id": cid, "doc_id": doc, "page": page,
                                                              "section": section, "sections": [section]})


def test_citation_tag_format_and_unknowns() -> None:
    assert citation_tag({"doc_id": "D", "page": 3, "section": "Clause 9.2"}) == "[D · p.3 · §Clause 9.2]"
    assert citation_tag({"doc_id": "D", "page": None, "section": None, "sections": ["Para 4"]}) == "[D · p.n/a · §Para 4]"
    assert citation_tag({"doc_id": "D"}) == "[D · p.n/a · §n/a]"


def test_context_block_maps_tags_to_chunk_ids_and_disambiguates_duplicates() -> None:
    text, tags = build_context([chunk("c1"), chunk("c2"), chunk("c3", page=2)])
    assert tags == {TAG1: "c1", "[docA · p.1 · §Para 1 #2]": "c2", TAG2.replace("Para 2", "Para 1"): "c3"}
    assert text.startswith(TAG1 + "\ntext of c1") and "text of c3" in text


def test_valid_citations_are_kept_and_reported_in_order() -> None:
    tags = {TAG1: "c1", TAG2: "c2"}
    clean, used, warns = validate_citations(f"Rate is 1% {TAG2}. Issued by CBDT {TAG1}.", tags)
    assert used == ["c2", "c1"] and warns == [] and clean == f"Rate is 1% {TAG2}. Issued by CBDT {TAG1}."


def test_invented_citations_are_stripped_and_flagged() -> None:
    tags = {TAG1: "c1"}
    clean, used, warns = validate_citations(
        f"A {TAG1}. B [docZ · p.9 · §Clause 1]. C [docA · p.1 · §Para 7] (see [note] and [1]).", tags)
    assert used == ["c1"] and "docZ" not in clean and "Para 7" not in clean
    assert "[note]" in clean and "[1]" in clean  # ordinary brackets untouched
    assert len(warns) == 2 and all("not in retrieved set" in w for w in warns)


def test_case_and_whitespace_variants_resolve_and_chunk_ids_accepted() -> None:
    tags = {TAG1: "docA#p1-0-abcdef12"}
    clean, used, _ = validate_citations("x [DOCA  ·  p.1 · §para 1] y [docA#p1-0-abcdef12]", tags)
    assert used == ["docA#p1-0-abcdef12"] and clean.count(TAG1) == 2


def test_multi_source_bracket_is_split_and_partially_stripped() -> None:
    tags = {TAG1: "c1", TAG2: "c2"}
    clean, used, warns = validate_citations("x [docA · p.1 · §Para 1; docA · p.2 · §Para 2; docQ · p.1 · §X]", tags)
    assert used == ["c1", "c2"] and f"{TAG1} {TAG2}" in clean and len(warns) == 1


def test_extract_gaps() -> None:
    assert extract_gaps("Answer.\n\n## Evidence gaps\n- no penalty section\n- rate unknown\n") == ["no penalty section", "rate unknown"]
    assert extract_gaps("**Evidence gaps**\n1. missing annex\n\n# Next\nx") == ["missing annex"]
    assert extract_gaps("fully answered") == []


# --------------------------------------------------------- synthesis node
def test_synthesis_returns_markdown_with_validated_citations(mini_deps) -> None:
    s = run(mini_deps, "standard", "Circular Beta amends Section Gamma")
    assert s["citations"] and all(c.chunk_id in s["context_chunk_ids"] for c in s["citations"])
    c = s["citations"][0]
    assert c.tag in s["answer"] and c.doc and c.page is not None and c.section and c.quote
    assert s["citation_warnings"] == [] and s["gaps"] == ["nothing further"]


def test_invented_citation_in_llm_output_is_removed_from_final_answer(mini_deps) -> None:
    mini_deps.llm.handler = lambda m: f"Claim one {TAG1}. Claim two [docX · p.4 · §Fake]."
    s = run(mini_deps, "standard", "Alpha Authority Circular Beta")
    assert "docX" not in s["answer"] and any("docX" in w for w in s["citation_warnings"])
    assert {c.chunk_id for c in s["citations"]} == {C1}


def test_answer_without_any_valid_citation_is_flagged_unverified(mini_deps) -> None:
    mini_deps.llm.handler = lambda m: "The rate is 1% [docX · p.1 · §Nope]."
    s = run(mini_deps, "standard", "Alpha Authority")
    assert s["answer"].startswith("> **Unverified:**") and s["citations"] == []
    assert any("no valid citation" in w for w in s["citation_warnings"]) and s["gaps"]


def test_no_evidence_gives_gap_disclosure_and_never_calls_llm(mini_deps) -> None:
    s = run(mini_deps, "standard", "anything", area_filter=["nonexistent-area"])
    assert s["answer"] == NO_EVIDENCE_ANSWER and s["citations"] == [] and s["gaps"] and mini_deps.llm.calls == []


def test_prompt_uses_shared_costar_and_guardrails_for_every_engine(mini_deps) -> None:
    from app.prompts import build_system_prompt

    for engine in ("standard", "hyde", "graph"):
        mini_deps.llm.calls.clear()
        run(mini_deps, engine, "Alpha Authority Circular Beta", practice_area="deal")
        (synth,) = mini_deps.llm.synth_calls
        assert synth[0].content == build_system_prompt("deal")  # identical prompt across engines
        assert "Sources:" in synth[-1].content and "Question: Alpha Authority Circular Beta" in synth[-1].content
    assert "indemnities" in synth[0].content.lower()
    tax = run(mini_deps, "standard", "Alpha Authority", practice_area="tax")
    assert mini_deps.llm.synth_calls[-1][0].content == build_system_prompt("tax") and tax["answer"]


def test_llm_failure_in_synthesis_is_contained(mini_deps) -> None:
    def boom(m):
        raise RuntimeError("rate limited")

    mini_deps.llm.handler = boom
    s = run(mini_deps, "standard", "Alpha Authority")
    assert any("synthesize" in e for e in s["errors"])
    assert "No answer generated" in s["answer"] and s["citations"] == []  # never a fabricated answer
    assert s["context_chunk_ids"] and any("unavailable" in g for g in s["gaps"])  # sources still listed
    assert "Synthesis disabled" not in " ".join(s["gaps"])


def test_hyde_llm_failure_falls_back_to_plain_query_and_stops_early(mini_deps) -> None:
    calls = []

    def boom(m):
        calls.append(1)
        raise TimeoutError("timed out")

    mini_deps.llm.handler = boom
    s = run(mini_deps, "hyde", "Alpha Authority", hyperparams=Hyperparams(hyde_n=5))
    assert s["hyde_passages"] == [] and any("hyde_expand" in e for e in s["errors"])
    assert s["vector_hits"]  # the plain query still retrieved
    assert len(calls) <= 3  # 2 failed HyDE calls, then stop burning timeouts; + the synthesis call


# -------------------------------------------------------------- standard RAG
def test_standard_rag_is_embed_vector_synthesis_only(mini_deps) -> None:
    s = run(mini_deps, "standard", "Section Gamma withholding rate", top_k=2)
    nodes = [e["node"] for e in s["events"]]
    assert nodes == ["vector", "synthesize"]
    assert len(s["vector_hits"]) == 2 and s["vector_hits"][0].chunk_id == C3 and s["vector_hits"][0].source == "vector"
    assert s["bm25_hits"] == [] and s["graph_hits"] == [] and mini_deps.llm.hyde_calls == []
    assert set(s["context_chunk_ids"]) == {h.chunk_id for h in s["vector_hits"]}
    assert s["timings"]["graph_traversal_ms"] == 0 and s["timings"]["retrieval_ms"] > 0


def test_standard_query_is_embedded_with_instruction_prefix(mini_deps) -> None:
    enc = mini_deps.embedder._model
    enc.calls.clear()
    run(mini_deps, "standard", "Section Gamma")
    assert enc.calls[0]["texts"][0].startswith("Represent this sentence for searching relevant passages: Section Gamma")


def test_standard_vector_toggle_off_gives_gap(mini_deps) -> None:
    s = run(mini_deps, "standard", "Section Gamma", enabled_nodes={"vector": False})
    assert s["vector_hits"] == [] and "Evidence gap" in s["answer"]


# ------------------------------------------------------------------ HyDE RAG
def test_hyde_generates_n_passages_from_distinct_angles(mini_deps) -> None:
    s = run(mini_deps, "hyde", "Section Gamma withholding")
    calls = mini_deps.llm.hyde_calls
    assert len(calls) == 3 and len(s["hyde_passages"]) == 3
    angles = [re.search(r"Angle: ([^-\n]+)", c[-1].content).group(1).strip() for c in calls]
    assert angles == ["statutory text", "procedural/compliance", "penalty/exposure"] == [a for a, _ in HYDE_ANGLES[:3]]
    assert len(set(s["hyde_passages"])) == 3
    assert [e["node"] for e in s["events"]] == ["hyde_expand", "vector", "synthesize"]
    assert s["timings"]["llm_ms"] > 0


def test_hyde_n_is_configurable(mini_deps) -> None:
    run(mini_deps, "hyde", "Section Gamma", hyperparams=Hyperparams(hyde_n=2))
    assert len(mini_deps.llm.hyde_calls) == 2
    mini_deps.llm.calls.clear()
    run(mini_deps, "hyde", "Section Gamma", hyperparams=Hyperparams(hyde_n=5))
    angles = [re.search(r"Angle: ([^-\n]+)", c[-1].content).group(1).strip() for c in mini_deps.llm.hyde_calls]
    assert len(angles) == 5 and len(set(angles)) == 5


def test_hyde_passages_are_embedded_as_documents_and_results_merged_deduped(mini_deps) -> None:
    enc = mini_deps.embedder._model
    enc.calls.clear()
    s = run(mini_deps, "hyde", "Section Gamma withholding", top_k=10)
    texts = [t for c in enc.calls for t in c["texts"]]
    assert sum(t.startswith("Represent this sentence") for t in texts) == 1  # only the original query is a "query"
    assert sum(t.startswith("Hypothetical passage") for t in texts) == 3
    got = [h.chunk_id for h in s["vector_hits"]]
    assert len(got) == len(set(got)) and [h.rank for h in s["vector_hits"]] == list(range(1, len(got) + 1))
    assert {h.source for h in s["vector_hits"]} <= {"vector", "hyde"} and any(h.source == "hyde" for h in s["vector_hits"])
    assert [h.score for h in s["vector_hits"]] == sorted((h.score for h in s["vector_hits"]), reverse=True)


def test_hyde_can_find_chunks_the_plain_query_misses(mini_deps) -> None:
    mini_deps.llm.handler = lambda m: ("Clause Delta of the agreement indemnifies tax under Section Gamma."
                                       if "HYPOTHETICAL" in m[0].content else ScriptedLLM.default_handler(m))
    q = "zzqq unrelated words"
    plain = run(mini_deps, "standard", q, top_k=1)["vector_hits"]
    hyde = run(mini_deps, "hyde", q, top_k=1)["vector_hits"]
    assert hyde[0].chunk_id == C4 and hyde[0].source == "hyde" and plain[0].chunk_id != C4


def test_hyde_toggle_off_degrades_to_standard(mini_deps) -> None:
    s = run(mini_deps, "hyde", "Section Gamma withholding", enabled_nodes={"hyde_expand": False})
    std = run(mini_deps, "standard", "Section Gamma withholding")
    assert mini_deps.llm.hyde_calls == [] and s["hyde_passages"] == []
    assert [h.chunk_id for h in s["vector_hits"]] == [h.chunk_id for h in std["vector_hits"]]


# ----------------------------------------------------- engines share everything but retrieval
def test_all_engines_share_state_schema_synthesis_and_llm(mini_deps) -> None:
    results = {e: run(mini_deps, e, "Alpha Authority Circular Beta") for e in ("standard", "hyde", "graph")}
    keys = [set(r) for r in results.values()]
    assert keys[0] == keys[1] == keys[2]
    assert all(r["answer"] and r["citations"] and r["engine"] == e for e, r in results.items())
    assert all({"retrieval_ms", "graph_traversal_ms", "llm_ms", "total_ms"} <= set(r["timings"]) for r in results.values())
    assert results["graph"]["graph_hits"] and not results["standard"]["graph_hits"] and not results["hyde"]["graph_hits"]
    assert results["standard"]["timings"]["graph_traversal_ms"] == results["hyde"]["timings"]["graph_traversal_ms"] == 0
