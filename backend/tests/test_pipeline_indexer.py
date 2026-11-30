"""End-to-end tests for app.pipeline.indexer (sample corpus, fake encoder, heuristic extractor)."""

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import Hyperparams
from app.pipeline.embeddings import Node2VecEmbedder, load_node_vectors
from app.pipeline.graph_store import NetworkXGraphStore
from app.pipeline.heuristic_extraction import HeuristicExtractor
from app.pipeline.indexer import IndexPaths, Indexer
from app.pipeline.vector_store import BM25Index


@pytest.fixture
def make_indexer(tmp_path, make_embedder, bge_tok):
    created: list[Indexer] = []

    def factory(root: Path | None = None, node2vec: bool = True, enc=None) -> Indexer:
        ix = Indexer(IndexPaths(root or tmp_path / "idx"), embedder=make_embedder(enc, cache=True),
                     extractor=HeuristicExtractor(), tokenizer=bge_tok,
                     node2vec=Node2VecEmbedder(dimensions=16, backend="svd", num_walks=5) if node2vec else None,
                     hyperparams=Hyperparams())
        created.append(ix)
        return ix

    yield factory
    for ix in created:
        ix.close()


@pytest.fixture
def built(make_indexer, raw_dir):
    ix = make_indexer()
    return ix, ix.ingest(raw_dir)


def test_ingest_sample_corpus_stats(built) -> None:
    ix, st = built
    assert (st.files, st.documents, st.skipped_files) == (12, 12, [])
    assert st.chunks == 22 and st.avg_tokens_per_chunk > 50 and st.max_tokens_per_chunk <= 600
    assert st.entities > 20 and st.relations > 20 and st.extraction_errors == 0
    assert st.extractor == "heuristic-v1" and st.node2vec_backend == "svd"
    assert st.totals["chunks"] == st.totals["vectors"] == st.totals["bm25"] == st.chunks
    assert st.totals["entities"] == st.entities and st.totals["relations"] == st.relations
    assert {"AMENDS", "CLARIFIES", "ISSUES", "REFERS_TO"} <= set(st.relation_types)
    assert {"Authority", "Circular", "Statute/Section"} <= set(st.entity_types)
    assert set(st.timings_s) >= {"1_load", "2_chunk", "2_extract", "3_normalise", "5_index", "total"}
    json.dumps(st.as_dict())


def test_all_indexes_are_persisted(built) -> None:
    ix, st = built
    p = ix.paths
    assert p.graph.exists() and p.bm25.exists() and p.node2vec.exists() and p.chunks_db.exists() and p.chroma.exists()
    graph = NetworkXGraphStore.from_file(p.graph)
    assert graph.stats()["nodes"] == st.entities
    assert len(load_node_vectors(p.node2vec)) == st.entities
    assert len(BM25Index.load(p.bm25)) == st.chunks


def test_dual_index_vector_and_bm25_share_chunk_ids(built) -> None:
    ix, _ = built
    assert set(ix.vectors.col.get()["ids"]) == set(ix.bm25.chunk_ids) == {d.metadata["chunk_id"] for d in ix.chunk_store.all()}


def test_graph_adjacency_entity_relation_target(built) -> None:
    ix, _ = built
    (cbdt,) = [n for n in ix.graph.find_nodes("CBDT")][:1]
    assert ix.graph.get_node(cbdt).name == "Central Board of Direct Taxes"
    preds = {(p, ix.graph.get_node(t).name) for p, t, _ in ix.graph.adjacency(cbdt)}
    assert ("ISSUES", "Circular SYN-CBDT-07/2025") in preds


def test_synonyms_collapse_to_one_authority_node(built) -> None:
    ix, _ = built
    assert ix.graph.find_nodes("CBDT")[0] == ix.graph.find_nodes("the Income Tax Department")[0] == ix.graph.find_nodes("Tax Authority")[0]
    names = [n.name for n in ix.graph.filter(__import__("app.pipeline.graph_store", fromlist=["GraphFilter"]).GraphFilter(entity_types={"Authority"})).nodes]
    assert names.count("Central Board of Direct Taxes") == 1 and "CBDT" not in names


def test_graph_hits_resolve_back_to_chunks_across_documents(built) -> None:
    ix, _ = built
    s143a = next(n for n in ix.graph.find_nodes("Section 143A of the SITA"))
    results = ix.graph_hits_to_chunks([s143a], k=20)
    docs = {c.metadata["doc_id"] for c, _ in results}
    # the multi-hop chain: CBDT circular -> SPA clauses -> due-diligence memo all cite Section 143A
    assert {"SAMPLE_tax_cbdt_circular_tds", "SAMPLE_deal_mock_spa", "SAMPLE_deal_due_diligence_memo"} <= docs
    assert all(c.metadata["filename"] and "page" in c.metadata for c, _ in results)
    only_deal = ix.graph_hits_to_chunks([s143a], k=20, practice_area="deal")
    assert only_deal and {c.metadata["practice_area"] for c, _ in only_deal} == {"deal"}
    # k-hop expansion from the circular reaches the SPA via the shared section
    hood = ix.graph.neighbors(ix.graph.find_nodes("Circular SYN-CBDT-07/2025"), k_hops=2)
    assert any(n.name.startswith("Clause 9.2") for n in hood.nodes)


def test_chunks_know_their_entities(built) -> None:
    ix, _ = built
    chunk = next(c for c in ix.chunk_store.all() if c.metadata["doc_id"] == "SAMPLE_tax_cbdt_circular_tds")
    assert chunk.metadata["entity_ids"]
    assert set(chunk.metadata["entity_ids"]) == set(ix.graph.nodes_for_chunk(chunk.metadata["chunk_id"]))


def test_vector_search_with_practice_area_filter(built) -> None:
    ix, _ = built
    hits = ix.vector_search("Basket indemnity cap Clause 9.5", k=3)
    assert hits[0].metadata["doc_id"] == "SAMPLE_deal_mock_spa"
    only_tax = ix.vector_search("Basket indemnity cap", k=10, practice_area="tax")
    assert only_tax and {h.metadata["practice_area"] for h in only_tax} == {"tax"}


def test_bm25_finds_exact_identifiers(built) -> None:
    ix, _ = built
    cid, _score = ix.bm25.search("IA-KYC-06 Suspicious Transaction Report", k=1)[0]
    assert ix.chunk_store.get(cid).metadata["doc_id"] == "SAMPLE_grc_internal_audit_sop"
    assert ix.load_bm25().chunk_ids == ix.bm25.chunk_ids


def test_reingest_is_idempotent_and_uses_embedding_cache(make_indexer, raw_dir, tmp_path) -> None:
    ix = make_indexer()
    first = ix.ingest(raw_dir)
    ix2 = make_indexer()  # new instance on the same directory (reloads graph from disk)
    second = ix2.ingest(raw_dir)
    assert second.totals["chunks"] == second.totals["vectors"] == first.chunks
    assert second.embedder_cache_hits == first.chunks
    assert second.totals["entities"] == first.entities and second.totals["relations"] == first.relations


def test_practice_area_filter_on_directory(make_indexer, raw_dir) -> None:
    ix = make_indexer(node2vec=False)
    st = ix.ingest(raw_dir, practice_area="grc")
    assert st.files == 4 and st.documents == 4 and len(st.skipped_files) == 8 and st.node2vec_backend is None
    assert {d.metadata["practice_area"] for d in ix.chunk_store.all()} == {"grc"}
    assert all(n.startswith("SAMPLE_tax") or n.startswith("SAMPLE_deal") for n in st.skipped_files)


def test_single_file_gets_the_given_practice_area(make_indexer, raw_dir, tmp_path) -> None:
    src = tmp_path / "plain_policy.json"
    src.write_text(json.dumps([{"id": "R1", "description": "Section 143A rate", "rate": 1}]))
    ix = make_indexer(node2vec=False)
    st = ix.ingest(src, practice_area="tax")
    assert st.files == 1 and {d.metadata["practice_area"] for d in ix.chunk_store.all()} == {"tax"}


def test_empty_directory(make_indexer, tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    st = make_indexer(node2vec=False).ingest(tmp_path / "empty")
    assert st.files == 0 and st.chunks == 0 and st.totals["chunks"] == 0


def test_extraction_errors_do_not_stop_indexing(make_indexer, raw_dir) -> None:
    from app.pipeline.entity_extraction import ChunkExtraction

    class Flaky(HeuristicExtractor):
        def extract_chunks(self, chunks):
            out = super().extract_chunks(chunks)
            out[0] = ChunkExtraction(chunk_id=out[0].chunk_id, error="boom")
            return out

    ix = make_indexer(node2vec=False)
    ix.extractor = Flaky()
    st = ix.ingest(raw_dir / "SAMPLE_deal_mock_spa.pdf")
    assert st.extraction_errors == 1 and st.chunks > 0 and st.totals["vectors"] == st.chunks
