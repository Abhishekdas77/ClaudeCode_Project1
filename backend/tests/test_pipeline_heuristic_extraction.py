"""Tests for the offline heuristic extractor."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.pipeline.chunking import chunk_documents
from app.pipeline.heuristic_extraction import HeuristicExtractor
from app.pipeline.ingestion import load_file


def extract(raw_dir: Path, name: str):
    chunks = chunk_documents(load_file(raw_dir / name))
    ex = HeuristicExtractor()
    return [ex.extract_chunk(c) for c in chunks]


def triples(results) -> set[tuple[str, str, str]]:
    return {(r.source, r.relation, r.target) for x in results for r in x.relations}


def test_cbdt_circular_relations(raw_dir) -> None:
    out = extract(raw_dir, "SAMPLE_tax_cbdt_circular_tds.pdf")
    t = triples(out)
    assert ("Central Board of Direct Taxes", "ISSUES", "Circular SYN-CBDT-07/2025") in t
    assert ("Circular SYN-CBDT-07/2025", "AMENDS", "Section 143A") in t
    assert ("Circular SYN-CBDT-07/2025", "CLARIFIES", "Section 92Q") in t
    assert ("Section 270B", "IMPOSES_PENALTY", "Section 143A") in t  # 270B penalises breach of 143A
    types = {e.name: e.type for x in out for e in x.entities}
    assert types["Circular SYN-CBDT-07/2025"] == "Circular" and types["Income Tax Department"] == "Authority"
    assert types["INR 8 lakh"] == "Threshold" and types["Form 26QZ"] == "Obligation"


def test_penalty_phrases_are_extracted(raw_dir) -> None:
    names = {e.name for x in extract(raw_dir, "SAMPLE_grc_spmla_extracts.pdf") for e in x.entities if e.type == "Penalty"}
    assert any("INR 10,000" in n for n in names)


def test_spa_clause_headings_link_to_cited_provisions(raw_dir) -> None:
    t = triples(extract(raw_dir, "SAMPLE_deal_mock_spa.pdf"))
    doc = "SAMPLE_deal_mock_spa"
    assert (f"Clause 9.2 [{doc}]", "REFERS_TO", "Section 143A of the SITA") in t
    assert (f"Clause 11.3 [{doc}]", "REFERS_TO", "Section 143A of the SITA") in t
    assert any(s == f"Clause 9.4 [{doc}]" and tgt == f"Clause 9.1 [{doc}]" for s, _, tgt in t)  # same-doc clause refs


def test_every_relation_endpoint_is_an_entity_and_stamped(raw_dir) -> None:
    for x in extract(raw_dir, "SAMPLE_grc_internal_audit_sop.docx") + extract(raw_dir, "SAMPLE_deal_mock_spa.pdf"):
        names = {e.name for e in x.entities}
        for r in x.relations:
            assert r.source in names and r.target in names and r.evidence_chunk_id == x.chunk_id


def test_text_without_entities_and_missing_chunk_id() -> None:
    out = HeuristicExtractor().extract_chunk(Document(page_content="nothing legal in here", metadata={}))
    assert out.entities == [] and out.relations == [] and len(out.chunk_id) == 12 and out.error is None
