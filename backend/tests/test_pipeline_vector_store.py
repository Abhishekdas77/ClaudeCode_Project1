"""Tests for app.pipeline.vector_store (Chroma HNSW, SQLite chunk store, BM25)."""

import json

import numpy as np
import pytest
from langchain_core.documents import Document

from app.pipeline.vector_store import (
    BM25Index, ChunkStore, VectorStore, bm25_tokenize, flatten_metadata,
)
from conftest import BowEncoder

TEXTS = {
    "tax": ("docT#p1-0-a", "Circular SYN-CBDT-07/2025 reduces the Section 143A TDS rate from 2% to 1%."),
    "tax2": ("docT#p1-9-b", "Form 26QZ must be filed within 15 days of quarter end."),
    "grc": ("docG#p1-0-c", "Control IA-KYC-06 tests that every Suspicious Transaction Report is filed within 7 days."),
    "deal": ("docD#p1-0-d", "Clause 9.2 tax indemnity covers failure to deduct tax under Section 143A."),
}
AREA = {"tax": "tax", "tax2": "tax", "grc": "grc", "deal": "deal"}


def make_chunks() -> list[Document]:
    return [Document(page_content=t, metadata={"chunk_id": cid, "doc_id": cid.split("#")[0], "practice_area": AREA[k],
                                               "page": 1, "section": None, "sections": ["Clause 9.2"], "token_count": 12})
            for k, (cid, t) in TEXTS.items()]


@pytest.fixture
def enc() -> BowEncoder:
    return BowEncoder()


@pytest.fixture
def vs(tmp_path, enc) -> VectorStore:
    store = VectorStore(tmp_path / "chroma")
    chunks = make_chunks()
    store.add_chunks(chunks, enc.encode([c.page_content for c in chunks]))
    return store


# ----------------------------------------------------------------- Chroma
def test_collection_uses_hnsw_cosine(vs) -> None:
    cfg = vs.config()
    assert cfg["space"] == "cosine" and cfg["ef_construction"] == 200 and cfg["ef_search"] == 100


def test_query_ranks_by_cosine_similarity(vs, enc) -> None:
    hits = vs.query(enc.encode(["Section 143A TDS rate"])[0], k=3)
    assert hits[0].chunk_id == "docT#p1-0-a" and hits[0].score > hits[-1].score
    assert 0 < hits[0].score <= 1.0 and hits[0].text == TEXTS["tax"][1]
    exact = vs.query(enc.encode([TEXTS["grc"][1]])[0], k=1)[0]
    assert exact.chunk_id == "docG#p1-0-c" and exact.score == pytest.approx(1.0, abs=1e-4)


def test_practice_area_and_doc_filtering(vs, enc) -> None:
    q = enc.encode(["Section 143A"])[0]
    assert {h.metadata["practice_area"] for h in vs.query(q, k=10, practice_area="tax")} == {"tax"}
    assert len(vs.query(q, k=10, practice_area="tax")) == 2
    assert {h.metadata["practice_area"] for h in vs.query(q, k=10, practice_area=["tax", "deal"])} == {"tax", "deal"}
    assert [h.chunk_id for h in vs.query(q, k=10, doc_ids="docD")] == ["docD#p1-0-d"]
    assert [h.chunk_id for h in vs.query(q, k=10, practice_area="tax", doc_ids=["docT"])] != []
    assert vs.query(q, k=10, practice_area="tax", doc_ids="docG") == []
    assert VectorStore.build_where() is None


def test_upsert_is_idempotent_delete_and_reset(vs, enc) -> None:
    chunks = make_chunks()
    vs.add_chunks(chunks, enc.encode([c.page_content for c in chunks]))
    assert len(vs) == 4
    vs.delete_doc("docT")
    assert len(vs) == 2
    vs.reset()
    assert len(vs) == 0 and vs.query(enc.encode(["x"])[0]) == []


def test_persistence_across_reopen(tmp_path, enc) -> None:
    a = VectorStore(tmp_path / "c")
    chunks = make_chunks()
    a.add_chunks(chunks, enc.encode([c.page_content for c in chunks]))
    b = VectorStore(tmp_path / "c")
    assert len(b) == 4 and b.config()["space"] == "cosine"
    assert b.query(enc.encode(["indemnity"])[0], k=1)[0].chunk_id == "docD#p1-0-d"


def test_metadata_is_chroma_safe_and_length_mismatch_rejected(vs, enc) -> None:
    flat = flatten_metadata({"a": None, "b": ["x", "y"], "c": 3, "d": "s", "e": {"k": 1}})
    assert flat == {"b": '["x", "y"]', "c": 3, "d": "s", "e": '{"k": 1}'}
    hit = vs.query(enc.encode(["tax indemnity"])[0], k=1)[0]
    assert json.loads(hit.metadata["sections"]) == ["Clause 9.2"] and "section" not in hit.metadata
    with pytest.raises(ValueError):
        vs.add_chunks(make_chunks(), enc.encode(["only one"]))


# --------------------------------------------------------------- chunk store
def test_chunk_store_roundtrip_and_queries(tmp_path) -> None:
    cs = ChunkStore(tmp_path / "c.sqlite")
    chunks = make_chunks()
    cs.upsert(chunks, {"docT#p1-0-a": ["cbdt", "s143a"]})
    cs.upsert(chunks)  # replace, no duplicates (entity ids reset to [])
    assert len(cs) == 4 and cs.doc_ids() == ["docD", "docG", "docT"]
    cs.upsert(chunks[:1], {"docT#p1-0-a": ["cbdt", "s143a"]})
    c = cs.get("docT#p1-0-a")
    assert c.page_content == TEXTS["tax"][1] and c.metadata["entity_ids"] == ["cbdt", "s143a"]
    assert c.metadata["sections"] == ["Clause 9.2"] and c.metadata["page"] == 1
    assert [d.metadata["chunk_id"] for d in cs.get_many(["docG#p1-0-c", "nope", "docT#p1-0-a"])] == ["docG#p1-0-c", "docT#p1-0-a"]
    assert {d.metadata["practice_area"] for d in cs.all("tax")} == {"tax"} and len(cs.all(["tax", "grc"])) == 3
    cs.delete_doc("docT")
    assert len(cs) == 2 and cs.get("docT#p1-0-a") is None
    cs.close()


# --------------------------------------------------------------------- BM25
def test_bm25_tokenizer_keeps_legal_identifiers() -> None:
    assert bm25_tokenize("Section 143A, Clause 9.2; IA-KYC-04 and SYN-CBDT-07/2025.") == [
        "section", "143a", "clause", "9.2", "ia-kyc-04", "and", "syn-cbdt-07/2025"]


def test_bm25_keyword_retrieval_and_filters() -> None:
    idx = BM25Index.from_chunks(make_chunks())
    assert len(idx) == 4
    top = idx.search("Form 26QZ", k=3)
    assert top[0][0] == "docT#p1-9-b" and all(s > 0 for _, s in top)
    assert idx.search("ia-kyc-06")[0][0] == "docG#p1-0-c"
    assert [c for c, _ in idx.search("143A", k=5)] and {c for c, _ in idx.search("143A", k=5, practice_area="deal")} == {"docD#p1-0-d"}
    assert idx.search("143A", practice_area="grc") == [] and idx.search("zzzzzz") == []
    assert idx.search("143A", doc_ids="docT")[0][0] == "docT#p1-0-a"
    assert BM25Index().search("anything") == []


def test_bm25_is_built_from_same_chunk_ids_as_vector_store(vs) -> None:
    idx = BM25Index.from_chunks(make_chunks())
    assert set(idx.chunk_ids) == set(vs.col.get()["ids"])


def test_bm25_save_load_same_results(tmp_path) -> None:
    idx = BM25Index.from_chunks(make_chunks())
    idx.save(tmp_path / "x" / "bm25.json")
    again = BM25Index.load(tmp_path / "x" / "bm25.json")
    assert again.search("tax indemnity Section 143A", k=4) == idx.search("tax indemnity Section 143A", k=4)
    assert again.chunk_ids == idx.chunk_ids
