"""Integrity tests for the SYNTHETIC SAMPLE corpus and data/eval/gold.json."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from sample_corpus.content import DOCS_BY_ID  # noqa: E402

RAW = ROOT / "data" / "raw"
GOLD = json.loads((ROOT / "data" / "eval" / "gold.json").read_text(encoding="utf-8"))
BANNER = "SYNTHETIC SAMPLE"
AREAS = ("tax", "grc", "deal")
TYPES = ("simple_keyword", "multi_hop", "vocab_mismatch")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract(path: Path) -> str:
    """Extract plain text from a generated sample file (incl. headers)."""
    if path.suffix == ".pdf":
        return norm(" ".join(p.extract_text() for p in PdfReader(path).pages))
    if path.suffix == ".docx":
        d = Document(path)
        header = " ".join(p.text for p in d.sections[0].header.paragraphs)
        return norm(" ".join([header] + [p.text for p in d.paragraphs]))
    return norm(path.read_text(encoding="utf-8"))


TEXT = {doc_id: extract(RAW / meta["filename"]) for doc_id, meta in GOLD["corpus"].items()}


def test_every_file_exists_and_is_labelled_synthetic() -> None:
    assert len(TEXT) >= 11
    for doc_id, text in TEXT.items():
        assert BANNER in text, f"{doc_id} lacks the SYNTHETIC SAMPLE banner"
        assert text.startswith(BANNER) or BANNER in text[:200]


def test_three_or_four_documents_per_practice_area() -> None:
    counts = Counter(m["practice_area"] for m in GOLD["corpus"].values())
    for area in AREAS:
        assert 3 <= counts[area] <= 4, counts


def test_formats_cover_pdf_docx_and_json_table() -> None:
    suffixes = {Path(m["filename"]).suffix for m in GOLD["corpus"].values()}
    assert {".pdf", ".docx", ".json"} <= suffixes


def test_question_counts_and_types() -> None:
    qs = GOLD["questions"]
    assert len(qs) >= 36
    assert len({q["qid"] for q in qs}) == len(qs)
    for area in AREAS:
        in_area = [q for q in qs if q["practice_area"] == area]
        assert len(in_area) >= 12
        assert {q["type"] for q in in_area} == set(TYPES)
        for t in TYPES:
            assert sum(q["type"] == t for q in in_area) >= 4


def test_question_required_fields() -> None:
    for q in GOLD["questions"]:
        assert q["question"].strip() and q["ground_truth_answer"].strip()
        assert q["facts"] and q["gold_triples"]
        for f in q["facts"]:
            assert set(f) >= {"fact", "doc", "section", "evidence_quote"}


@pytest.mark.parametrize("q", GOLD["questions"], ids=lambda q: q["qid"])
def test_facts_resolve_to_real_section_text(q: dict) -> None:
    for f in q["facts"]:
        doc = DOCS_BY_ID[f["doc"]]
        sections = {label: (heading, body) for label, heading, body in doc.sections}
        assert f["section"] in sections, f"{q['qid']}: no section {f['section']} in {f['doc']}"
        heading, body = sections[f["section"]]
        quote = norm(f["evidence_quote"])
        assert quote in norm(f"{heading} {body}") or doc.kind == "json" and quote in norm(heading), (
            f"{q['qid']}: quote not in {f['doc']} / {f['section']}: {quote!r}"
        )
        # and the rendered file contains it too
        assert quote in TEXT[f["doc"]], f"{q['qid']}: quote missing from generated file"


def test_triples_use_known_entities_and_predicates() -> None:
    ents, preds = GOLD["entities"], set(GOLD["predicate_vocabulary"])
    for q in GOLD["questions"]:
        for t in q["gold_triples"]:
            assert t["source"] in ents and t["target"] in ents, (q["qid"], t)
            assert t["predicate"] in preds, (q["qid"], t)


def test_synonym_variants_and_cross_document_links_exist() -> None:
    joined = " ".join(TEXT.values())
    for variant in ("CBDT", "Income Tax Department", "Tax Authority"):
        assert variant in joined
    assert {"CBDT", "Income Tax Dept", "Tax Authority"} <= set(GOLD["entities"]["cbdt"]["aliases"])
    # authority -> circular -> section -> SPA clause chain spans documents
    assert "Section 143A" in TEXT["SAMPLE_tax_cbdt_circular_tds"]
    assert "Section 143A" in TEXT["SAMPLE_deal_mock_spa"]
    assert "Section 143A" in TEXT["SAMPLE_deal_due_diligence_memo"]
    assert "Paragraph 14" in TEXT["SAMPLE_grc_internal_audit_sop"]


def test_surface_links_point_to_entities() -> None:
    for link in GOLD["surface_links"]:
        assert link["canonical"] in GOLD["entities"]
