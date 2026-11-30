"""Tests for app.pipeline.tokenization (bge tokenizer + entity normaliser)."""

import json
from pathlib import Path

import pytest

from app.pipeline.entity_extraction import ChunkExtraction, Entity, Relation
from app.pipeline.tokenization import (
    EntityRegistry, SectionKey, normalise_extractions, parse_section,
)

ROOT = Path(__file__).resolve().parents[2]
CBDT_VARIANTS = ["CBDT", "Income Tax Dept", "Income Tax Department", "Tax Authority",
                 "the Income Tax Department", "Central Board of Direct Taxes", "the Board",
                 "income-tax dept."]


# ------------------------------------------------------------------ tokenizer
def test_token_counts_and_subwords(bge_tok) -> None:
    assert bge_tok.count("") == 0
    assert bge_tok.count("Section 143A of the SITA") == 7
    pieces = bge_tok.tokenize("CBDT circulars")
    assert isinstance(pieces, list) and len(pieces) > 2 and any(p.startswith("##") for p in pieces)
    assert bge_tok("Section 143A") == bge_tok.count("Section 143A")  # usable as length_function


def test_512_limit_check_counts_special_tokens(bge_tok) -> None:
    assert bge_tok.max_content_tokens == 510
    ok = bge_tok.check("word " * 510)
    assert (ok.n_tokens, ok.fits, ok.overflow) == (510, True, 0)
    over = bge_tok.check("word " * 511)
    assert (over.n_tokens, over.fits, over.overflow, over.limit) == (511, False, 1, 512)
    assert bge_tok.check("word " * 600).overflow == 90


def test_check_with_fake_tokenizer(word_tok) -> None:
    assert word_tok.check("a b c").fits and not word_tok.check("w " * 511).fits


# ------------------------------------------------------------------- registry
def test_cbdt_variants_collapse_to_one_node() -> None:
    reg = EntityRegistry.from_json()
    ids = {reg.resolve(v, "Authority").entity_id for v in CBDT_VARIANTS}
    assert ids == {"central-board-of-direct-taxes"}
    assert reg.resolve("Tax Authority").name == "Central Board of Direct Taxes"


def test_other_authorities_do_not_merge_with_cbdt() -> None:
    reg = EntityRegistry.from_json()
    ids = {reg.resolve(v).entity_id for v in ["RBI", "the Regulator", "FIU", "Director, FIU", "CGA", "GST Department"]}
    assert len(ids) == 3 and "central-board-of-direct-taxes" not in ids


def test_gold_authority_aliases_resolve_to_one_node_each() -> None:
    gold = json.loads((ROOT / "data/eval/gold.json").read_text(encoding="utf-8"))
    reg = EntityRegistry.from_json()
    for gid in ("cbdt", "cga", "rbi", "fiu"):
        e = gold["entities"][gid]
        got = {reg.resolve(s, e["type"]).entity_id for s in [e["name"], *e["aliases"]]}
        assert len(got) == 1, (gid, got)


@pytest.mark.parametrize("a,b", [
    ("Sec. 143A of the SITA", "Section 143A"), ("s.143A", "Section 143A of the SITA"),
    ("SPMLA Section 13", "Section 13 of the SPMLA"), ("Rule 48A", "rule 48a"),
])
def test_section_variants_same_entity(a: str, b: str) -> None:
    reg = EntityRegistry.from_json()
    assert reg.resolve(a).entity_id == reg.resolve(b).entity_id


def test_neighbouring_sections_never_merge() -> None:
    reg = EntityRegistry.from_json()
    a, b = reg.resolve("Section 143A of the SITA"), reg.resolve("Section 143B of the SITA")
    assert a.entity_id != b.entity_id
    assert reg.resolve("Circular SYN-CBDT-07/2025").entity_id != reg.resolve("Circular SYN-CBDT-02/2023").entity_id


def test_bare_section_ambiguous_across_acts_stays_separate() -> None:
    reg = EntityRegistry.from_json()
    s1 = reg.resolve("Section 12 of the SPMLA").entity_id
    s2 = reg.resolve("Section 12 of the SITA").entity_id
    bare = reg.resolve("Section 12")
    assert s1 != s2 and bare.entity_id not in {s1, s2} and bare.method == "new"


def test_acronym_and_fuzzy_matching() -> None:
    reg = EntityRegistry(fuzzy_threshold=0.88)
    eid = reg.register("Foreign Exchange Management Authority", "Authority")
    assert reg.resolve("FEMA").entity_id == eid and reg.resolve("FEMA").method == "exact"  # alias learned
    reg2 = EntityRegistry()
    eid2 = reg2.register("Foreign Exchange Management Authority", "Authority")
    assert reg2.resolve("FEMA").method == "acronym"
    fz = reg2.resolve("Foreign Exchange Managment Authority")
    assert fz.entity_id == eid2 and fz.method == "fuzzy" and fz.score >= 0.88
    assert reg2.resolve("Completely Different Body").method == "new"


def test_resolve_without_create_returns_none() -> None:
    assert EntityRegistry.from_json().resolve("Unknown Org", create=False) is None


def test_parse_section_keys() -> None:
    assert parse_section("Sec. 143A of the SITA") == SectionKey("Section", "143A", "SITA")
    assert parse_section("Section 2(1)(z)") == SectionKey("Section", "2(1)(Z)", None)
    assert parse_section("Clause 9.2") == SectionKey("Clause", "9.2")
    assert parse_section("Section 143A deduction rules") is None
    assert parse_section("Sellers") is None


# ---------------------------------------------------- normalise_extractions
def ext(chunk_id: str, entities: list[tuple[str, str]], relations: list[tuple[str, str, str]]) -> ChunkExtraction:
    return ChunkExtraction(
        chunk_id=chunk_id, entities=[Entity(name=n, type=t) for n, t in entities],
        relations=[Relation(source=s, relation=r, target=t, evidence_chunk_id=chunk_id) for s, r, t in relations])


def test_normalise_merges_synonyms_across_chunks() -> None:
    extractions = [
        ext("c1", [("CBDT", "Authority"), ("Circular SYN-CBDT-07/2025", "Circular"), ("Section 143A of the SITA", "Statute/Section")],
            [("CBDT", "ISSUES", "Circular SYN-CBDT-07/2025"), ("Circular SYN-CBDT-07/2025", "AMENDS", "Section 143A of the SITA")]),
        ext("c2", [("Income Tax Department", "Authority"), ("Section 143A", "Statute/Section")],
            [("Income Tax Department", "REFERS_TO", "Section 143A")]),
        ext("c3", [("Tax Authority", "Authority")], [("Tax Authority", "REFERS_TO", "Tax Authority")]),  # self loop
    ]
    g = normalise_extractions(extractions, EntityRegistry.from_json())
    by_id = {e["entity_id"]: e for e in g.entities}
    cbdt = by_id["central-board-of-direct-taxes"]
    assert {m["chunk_id"] for m in cbdt["mentions"]} == {"c1", "c2", "c3"}
    assert len([e for e in g.entities if e["type"] == "Authority"]) == 1
    sec = by_id["section-143a-of-sita"]
    assert len(sec["mentions"]) == 2
    triples = {(r.source_id, r.relation, r.target_id): r.evidence_chunk_ids for r in g.relations}
    assert triples[("central-board-of-direct-taxes", "REFERS_TO", "section-143a-of-sita")] == ["c2"]
    assert triples[("central-board-of-direct-taxes", "ISSUES", "circular-syn-cbdt-07-2025")] == ["c1"]
    assert all(s != t for s, _, t in triples)  # self-loop dropped
    assert g.resolutions["Tax Authority"] == "central-board-of-direct-taxes"


def test_normalise_bare_section_binds_to_qualified_regardless_of_order() -> None:
    forward = [ext("a", [("Section 143A", "Statute/Section")], []), ext("b", [("Section 143A of the SITA", "Statute/Section")], [])]
    g = normalise_extractions(forward, EntityRegistry.from_json())
    assert [e["entity_id"] for e in g.entities] == ["section-143a-of-sita"]
    assert len(g.entities[0]["mentions"]) == 2


def test_normalise_records_alias_and_audit_callback() -> None:
    seen: list[tuple[str, str]] = []
    e = Entity(name="CBDT", type="Authority", aliases=["Board of Direct Taxes"])
    g = normalise_extractions([ChunkExtraction(chunk_id="c", entities=[e])], EntityRegistry.from_json(),
                              on_resolve=lambda s, r: seen.append((s, r.method)))
    assert ("CBDT", "exact") in seen
    assert "Board of Direct Taxes" in g.entities[0]["aliases"]


def test_every_surface_form_becomes_an_alias_for_entity_linking() -> None:
    extractions = [ext("a", [("Section 143A of the SITA", "Statute/Section")], []),
                   ext("b", [("Section 143A", "Statute/Section"), ("s.143A", "Statute/Section")], [])]
    g = normalise_extractions(extractions, EntityRegistry.from_json())
    (e,) = g.entities
    assert {"Section 143A", "s.143A", "Section 143A of the SITA"} <= set(e["aliases"]) | {e["name"]}
