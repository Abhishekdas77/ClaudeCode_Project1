"""Tests for app.pipeline.chunking (token-length, clause-aware splitting)."""

import re
from pathlib import Path

import pytest
from langchain_core.documents import Document
from pypdf import PdfReader

from app.config import Hyperparams
from app.pipeline.chunking import (
    build_splitter, chunk_documents, clause_integrity, locate_chunks, make_chunk_id,
)
from app.pipeline.ingestion import load_directory, load_file
from sample_corpus.content import DOCS_BY_ID

SPA_ID = "SAMPLE_deal_mock_spa"


def spa_docs(raw_dir: Path) -> list[Document]:
    return load_file(raw_dir / f"{SPA_ID}.pdf")


def spa_clauses() -> list[str]:
    return [body for _, _, body in DOCS_BY_ID[SPA_ID].sections]


def naive_docs(raw_dir: Path) -> list[Document]:
    """Raw hard-wrapped PyPDF text, one Document per page (what a plain splitter would see)."""
    reader = PdfReader(raw_dir / f"{SPA_ID}.pdf")
    return [Document(page_content=p.extract_text(), metadata={"doc_id": "raw", "page": i, "section": None})
            for i, p in enumerate(reader.pages, start=1)]


# ----------------------------------------------------------- clause integrity
@pytest.mark.parametrize("size,overlap", [(600, 60), (150, 15), (120, 12)])
def test_spa_clause_integrity_is_perfect_with_clause_aware_splitting(raw_dir, bge_tok, size, overlap) -> None:
    chunks = chunk_documents(spa_docs(raw_dir), Hyperparams(chunk_size=size, chunk_overlap=overlap), bge_tok)
    result = clause_integrity(spa_clauses(), chunks, size, bge_tok)
    assert result.total == 12 and result.oversize == 0
    assert result.ratio == 1.0, f"broken clauses: {result.broken}"


@pytest.mark.parametrize("size,overlap", [(150, 15), (120, 12)])
def test_clause_aware_beats_plain_splitter_on_clause_integrity(raw_dir, bge_tok, size, overlap) -> None:
    hp = Hyperparams(chunk_size=size, chunk_overlap=overlap)
    aware = clause_integrity(spa_clauses(), chunk_documents(spa_docs(raw_dir), hp, bge_tok), size, bge_tok)
    plain = clause_integrity(
        spa_clauses(), chunk_documents(naive_docs(raw_dir), hp, bge_tok, clause_aware=False), size, bge_tok)
    assert aware.ratio > plain.ratio, (aware, plain)


def test_clause_spanning_a_page_break_is_not_cut(raw_dir, bge_tok) -> None:
    docs = spa_docs(raw_dir)
    assert "market changes are excluded" in docs[1].page_content  # Clause 11.3 tail is on page 2
    chunks = chunk_documents(docs, Hyperparams(chunk_size=150, chunk_overlap=15), bge_tok)
    mac = next(c for c in chunks if "Clause 11.3" in c.metadata["sections"])
    assert "General economic or market changes are excluded." in mac.page_content
    assert mac.metadata["pages"] == [1, 2] and mac.metadata["page"] == 1


# ------------------------------------------------------------- size / metadata
def test_default_hyperparams_are_600_60_and_chunks_respect_token_limit(raw_dir, bge_tok) -> None:
    docs = load_directory(raw_dir, pattern="SAMPLE_*")
    chunks = chunk_documents(docs, tokenizer=bge_tok)  # defaults from settings
    assert chunks and all(c.metadata["token_count"] <= 600 for c in chunks)
    assert all(c.metadata["token_count"] == bge_tok.count(c.page_content) for c in chunks[:20])


def test_chunk_provenance_metadata_and_deterministic_ids(raw_dir, bge_tok) -> None:
    hp = Hyperparams(chunk_size=150, chunk_overlap=15)
    a = chunk_documents(spa_docs(raw_dir), hp, bge_tok)
    b = chunk_documents(spa_docs(raw_dir), hp, bge_tok)
    assert [c.metadata["chunk_id"] for c in a] == [c.metadata["chunk_id"] for c in b]
    assert len({c.metadata["chunk_id"] for c in a}) == len(a)
    assert [c.metadata["chunk_index"] for c in a] == list(range(len(a)))
    for c in a:
        m = c.metadata
        assert {"doc_id", "filename", "practice_area", "ingest_timestamp", "content_hash", "page",
                "section", "sections", "token_count", "start_index"} <= set(m)
        assert m["filename"] == f"{SPA_ID}.pdf" and m["practice_area"] == "deal"
    tax = next(c for c in a if c.page_content.startswith("Clause 9.2"))
    assert tax.metadata["section"] == "Clause 9.2"


def test_each_chunk_text_appears_at_its_start_index(raw_dir, bge_tok) -> None:
    docs = spa_docs(raw_dir)
    chunks = chunk_documents(docs, Hyperparams(chunk_size=150, chunk_overlap=15), bge_tok)
    merged = docs[0].page_content + " " + docs[1].page_content  # page 2 continues Clause 11.3
    assert chunks[0].metadata["start_index"] == 0
    for c in chunks:
        start = c.metadata["start_index"]
        assert merged[start:start + len(c.page_content)] == c.page_content


def test_locate_chunks_handles_overlap_and_missing_whitespace() -> None:
    text = "alpha beta gamma delta epsilon"
    assert locate_chunks(text, ["alpha beta gamma", "gamma delta", "delta epsilon"]) == [0, 11, 17]
    assert locate_chunks(text, ["zzz"]) == [0]


def test_chunk_id_format() -> None:
    cid = make_chunk_id("doc", 3, 120, "text")
    assert cid.startswith("doc#p3-120-") and make_chunk_id("doc", None, 0, "t").startswith("doc#p0-0-")


# ------------------------------------------------------ separators (fake tokenizer)
def long_clause(n_sentences: int) -> str:
    return " ".join(f"The party shall perform obligation number {i} in full." for i in range(n_sentences))


def test_boundaries_fall_on_clause_headings(word_tok) -> None:
    text = "\n\n".join(f"Section {i} - Title {i}\n{long_clause(2)}" for i in range(1, 7))
    doc = Document(page_content=text, metadata={"doc_id": "d", "page": None, "section": None})
    chunks = chunk_documents([doc], Hyperparams(chunk_size=60, chunk_overlap=6), word_tok)
    assert len(chunks) >= 3
    assert all(re.match(r"Section \d+ - Title", c.page_content) for c in chunks)
    for i in range(1, 7):  # every clause is entire in some chunk
        clause = f"Section {i} - Title {i}\n{long_clause(2)}"
        assert any(clause in c.page_content for c in chunks)


def test_oversize_clause_splits_only_at_sentence_boundaries(word_tok) -> None:
    text = f"Clause 4 - Long clause\n{long_clause(30)}"
    doc = Document(page_content=text, metadata={"doc_id": "d", "page": None, "section": None})
    chunks = chunk_documents([doc], Hyperparams(chunk_size=50, chunk_overlap=5), word_tok)
    assert len(chunks) > 3
    assert all(c.page_content.rstrip().endswith(".") or c.page_content.endswith("Long clause") for c in chunks)
    assert all(c.metadata["token_count"] <= 50 for c in chunks)
    # first chunk holds the heading, later chunks inherit its section
    assert {c.metadata["section"] for c in chunks} == {"Clause 4"}


def test_numbered_subclauses_are_preferred_split_points(word_tok) -> None:
    items = "\n".join(f"({chr(97 + i)}) {long_clause(1)} Additional words to add weight here." for i in range(8))
    doc = Document(page_content=f"Clause 7 - Conditions\n{items}", metadata={"doc_id": "d", "page": None, "section": None})
    chunks = chunk_documents([doc], Hyperparams(chunk_size=50, chunk_overlap=5), word_tok)
    assert len(chunks) >= 3
    assert all(re.match(r"(Clause 7 - Conditions|\([a-h]\) )", c.page_content) for c in chunks)


def test_non_paged_documents_are_not_merged(word_tok) -> None:
    docs = [Document(page_content=f"RT-0{i} - Row\nrate: {i}",
                     metadata={"doc_id": "tbl", "page": None, "section": f"RT-0{i}"}) for i in range(3)]
    chunks = chunk_documents(docs, Hyperparams(chunk_size=100, chunk_overlap=10), word_tok)
    assert [c.metadata["section"] for c in chunks] == ["RT-00", "RT-01", "RT-02"]
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 2]


def test_build_splitter_uses_token_length(word_tok) -> None:
    sp = build_splitter(5, 1, word_tok.count)
    parts = sp.split_text("one two three four five six seven eight nine ten")
    assert all(word_tok.count(p) <= 5 for p in parts) and len(parts) >= 2


def test_numbered_list_items_are_preferred_split_points(word_tok) -> None:
    items = "\n".join(f"{i}. {long_clause(1)} Additional words to add weight here." for i in range(1, 9))
    doc = Document(page_content=f"Article 2 - Duties\n{items}", metadata={"doc_id": "d", "page": None, "section": None})
    chunks = chunk_documents([doc], Hyperparams(chunk_size=50, chunk_overlap=5), word_tok)
    assert len(chunks) >= 3
    assert all(re.match(r"(Article 2 - Duties|\d\. )", c.page_content) for c in chunks)


def test_every_chunk_records_the_settings_that_built_it(word_tok) -> None:
    """The index's staleness check reads these two fields: they must be exactly the settings used."""
    from langchain_core.documents import Document

    from app.config import Hyperparams
    from app.pipeline.chunking import chunk_documents

    text = " ".join(f"word{i}" for i in range(400))
    doc = Document(page_content=text, metadata={"doc_id": "d", "filename": "d.pdf", "page": 1, "source": "d.pdf"})
    for size, overlap in [(100, 10), (250, 25)]:
        chunks = chunk_documents([doc], Hyperparams(chunk_size=size, chunk_overlap=overlap), word_tok)
        assert len(chunks) > 1
        assert {(c.metadata["chunk_size"], c.metadata["chunk_overlap"]) for c in chunks} == {(size, overlap)}
