"""Tests for app.pipeline.embeddings (bge embedder, Node2Vec)."""

import sys

import networkx as nx
import numpy as np
import pytest

from app.pipeline.embeddings import (
    QUERY_INSTRUCTION, BgeEmbedder, EmbeddingError, Node2VecEmbedder, load_node_vectors, save_node_vectors,
)
from conftest import BowEncoder


def cos(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ------------------------------------------------------------- bge embedder
def test_documents_are_1024_dim_and_normalised(make_embedder) -> None:
    vecs = make_embedder().embed_documents(["Section 143A of the SITA", "indemnity cap"])
    assert vecs.shape == (2, 1024) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)
    assert make_embedder().embed_documents([]).shape == (0, 1024)


def test_query_gets_instruction_prefix_but_documents_do_not(make_embedder) -> None:
    enc = BowEncoder()
    emb = make_embedder(enc)
    emb.embed_query("what is the TDS rate")
    emb.embed_documents(["what is the TDS rate"])
    assert enc.calls[0]["texts"] == [QUERY_INSTRUCTION + "what is the TDS rate"]
    assert enc.calls[1]["texts"] == ["what is the TDS rate"]
    assert emb.embed_query("x").shape == (1024,)


def test_wrong_dimension_or_unnormalised_output_is_rejected(make_embedder) -> None:
    with pytest.raises(EmbeddingError, match="1024"):
        make_embedder(BowEncoder(dim=384)).embed_documents(["a b c"])
    with pytest.raises(EmbeddingError, match="normalised"):
        enc = BowEncoder(normalise=False)
        make_embedder(enc).embed_documents(["many words words words words"])
    bad = BowEncoder()
    bad.encode = lambda texts, **kw: np.full((len(texts), 1024), np.nan, dtype=np.float32)
    with pytest.raises(EmbeddingError, match="NaN"):
        make_embedder(bad).embed_documents(["x"])


def test_batch_size_is_forwarded(make_embedder) -> None:
    enc = BowEncoder()
    make_embedder(enc, batch_size=7).embed_documents(["a one", "b two"])
    assert enc.calls[0]["batch_size"] == 7


def test_disk_cache_avoids_reencoding_and_survives_new_instance(make_embedder) -> None:
    enc = BowEncoder()
    a = make_embedder(enc, cache=True)
    v1 = a.embed_documents(["alpha beta", "gamma delta"])
    assert a.stats == {"cache_hits": 0, "encoded_texts": 2, "encoded_windows": 2}
    v2 = a.embed_documents(["gamma delta", "alpha beta", "new text"])
    assert a.stats["cache_hits"] == 2 and a.stats["encoded_texts"] == 3
    assert np.allclose(v2[1], v1[0]) and np.allclose(v2[0], v1[1])
    enc2 = BowEncoder()
    b = make_embedder(enc2, cache=True)
    b.embed_documents(["alpha beta"])
    assert enc2.calls == [] and b.stats["cache_hits"] == 1


def test_cache_is_separate_for_queries_and_documents(make_embedder) -> None:
    emb = make_embedder(cache=True)
    d, q = emb.embed_documents(["tax rate"])[0], emb.embed_query("tax rate")
    assert not np.allclose(d, q)  # the instruction prefix changes the vector


def test_corrupt_cache_entry_is_ignored(make_embedder, tmp_path) -> None:
    emb = make_embedder(cache=True)
    key = emb._key("doc", "hello world")
    (tmp_path / "ecache" / f"{key}.npy").write_bytes(b"garbage")
    assert emb.embed_documents(["hello world"]).shape == (1, 1024)


def test_long_text_is_windowed_and_mean_pooled(make_embedder, word_tok) -> None:
    enc = BowEncoder()
    emb = make_embedder(enc, tokenizer=word_tok, window_overlap=10)
    text = " ".join(f"w{i}" for i in range(1200))
    vec = emb.embed_documents([text])[0]
    windows = enc.calls[0]["texts"]
    assert len(windows) == 3 and all(len(w.split()) <= 510 for w in windows)
    assert windows[0].split()[-10:] == windows[1].split()[:10]  # overlap
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-4 and emb.stats["encoded_windows"] == 3


def test_windows_helper_short_text_unchanged(word_tok) -> None:
    assert word_tok.windows("a b c") == ["a b c"]
    with pytest.raises(ValueError):
        word_tok.windows("a b c", max_tokens=5, overlap=5)


def test_real_bge_model_if_available(bge_tok) -> None:
    emb = BgeEmbedder(tokenizer=bge_tok)
    try:
        docs = emb.embed_documents(["CBDT issued a circular amending Section 143A.", "The Sellers indemnify the Buyer."])
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"bge model unavailable: {exc}")
    assert docs.shape == (2, 1024) and np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-3)
    q = emb.embed_query("Which authority amended the TDS section?")
    assert cos(q, docs[0]) > cos(q, docs[1])


# ----------------------------------------------------------------- Node2Vec
def two_cliques() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for group in (["a1", "a2", "a3", "a4"], ["b1", "b2", "b3", "b4"]):
        for i, u in enumerate(group):
            for v in group[i + 1:]:
                g.add_edge(u, v, key=f"{u}{v}")
    g.add_edge("a1", "b1", key="bridge")
    g.add_node("lonely")
    return g


def test_node2vec_svd_separates_communities_and_is_deterministic() -> None:
    n2v = Node2VecEmbedder(dimensions=16, backend="svd", seed=7)
    v = n2v.fit(two_cliques())
    assert n2v.backend_used == "svd" and len(v) == 9 and all(x.shape == (16,) for x in v.values())
    assert all(abs(np.linalg.norm(x) - 1) < 1e-4 for x in v.values())
    within = np.mean([cos(v["a2"], v["a3"]), cos(v["b2"], v["b3"])])
    across = np.mean([cos(v["a2"], v["b3"]), cos(v["a3"], v["b2"])])
    assert within > across
    again = Node2VecEmbedder(dimensions=16, backend="svd", seed=7).fit(two_cliques())
    assert all(np.allclose(v[k], again[k]) for k in v)


def test_node2vec_handles_tiny_empty_and_edgeless_graphs() -> None:
    assert Node2VecEmbedder(backend="svd").fit(nx.MultiDiGraph()) == {}
    g = nx.MultiDiGraph()
    g.add_nodes_from(["x", "y"])
    out = Node2VecEmbedder(dimensions=8, backend="svd").fit(g)
    assert set(out) == {"x", "y"} and out["x"].shape == (8,)
    g.add_edge("x", "y", key="k")  # 2 nodes < requested dims -> padded to 8
    assert Node2VecEmbedder(dimensions=8, backend="svd").fit(g)["x"].shape == (8,)


def test_auto_backend_falls_back_when_node2vec_unavailable(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "node2vec", None)
    n2v = Node2VecEmbedder(dimensions=8)
    n2v.fit(two_cliques())
    assert n2v.backend_used == "svd"


def test_node2vec_library_backend_when_installed() -> None:
    try:
        import node2vec  # noqa: F401
        import gensim  # noqa: F401
    except Exception:
        pytest.skip("node2vec/gensim not importable in this environment")
    n2v = Node2VecEmbedder(dimensions=16, backend="node2vec", num_walks=5, walk_length=8)
    vecs = n2v.fit(two_cliques())
    assert n2v.backend_used == "node2vec" and len(vecs) == 9


def test_node_vector_roundtrip(tmp_path) -> None:
    v = Node2VecEmbedder(dimensions=8, backend="svd").fit(two_cliques())
    save_node_vectors(v, tmp_path / "n.npz")
    back = load_node_vectors(tmp_path / "n.npz")
    assert set(back) == set(v) and all(np.allclose(back[k], v[k]) for k in v)
