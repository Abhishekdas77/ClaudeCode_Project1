"""Step 4: dense bge-large-en-v1.5 embeddings and Node2Vec graph-node embeddings.

* :class:`BgeEmbedder` returns L2-normalised 1024-dim vectors (validated on every call),
  uses the bge *query instruction* for queries only, batches inputs, and caches vectors on
  disk keyed by ``sha256(model | kind | text)``. Texts longer than 510 content tokens are
  embedded as overlapping windows and mean-pooled (ARCHITECTURE.md decision 1).
* :class:`Node2VecEmbedder` embeds entity-graph nodes with the ``node2vec`` library when it
  is installed, otherwise with the same biased random walks factorised via PPMI-SVD.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Literal, Sequence

import networkx as nx
import numpy as np

from app.pipeline.tokenization import DEFAULT_MODEL, BgeTokenizer

log = logging.getLogger(__name__)

EMBEDDING_DIM = 1024
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingError(RuntimeError):
    """Raised when embeddings have the wrong shape, are non-finite or not normalised."""


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


class BgeEmbedder:
    """bge-large-en-v1.5 embedder with batching, windowing and a disk cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        model: Any | None = None,
        tokenizer: BgeTokenizer | None = None,
        batch_size: int = 32,
        cache_dir: Path | str | None = None,
        expected_dim: int = EMBEDDING_DIM,
        window_overlap: int = 64,
        device: str | None = None,
    ) -> None:
        """
        Args:
            model_name: HF model id.
            model: Pre-built object with ``encode(list[str], ...)`` (SentenceTransformer or a
                test double); loaded lazily from ``model_name`` when ``None``.
            tokenizer: Token counter used for windowing (defaults to the bge tokenizer).
            batch_size: Encoder batch size.
            cache_dir: Directory for ``.npy`` vector files (``None`` disables the cache).
            expected_dim: Required vector size (asserted on every call).
            window_overlap: Token overlap between windows of over-long texts.
        """
        self.model_name = model_name
        self._model = model
        self.tokenizer = tokenizer or BgeTokenizer(model_name)
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.expected_dim = expected_dim
        self.window_overlap = window_overlap
        self.device = device
        self.stats = {"cache_hits": 0, "encoded_texts": 0, "encoded_windows": 0}
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- model ----------------------------------------------------------
    @property
    def model(self) -> Any:
        """The sentence-transformers model (loaded on first use, local cache first)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    # -- validation -----------------------------------------------------
    def validate(self, vecs: np.ndarray) -> np.ndarray:
        """Assert shape ``(n, expected_dim)``, finite values and unit L2 norm."""
        if vecs.ndim != 2 or vecs.shape[1] != self.expected_dim:
            raise EmbeddingError(f"expected (n, {self.expected_dim}) embeddings, got {vecs.shape}")
        if not np.isfinite(vecs).all():
            raise EmbeddingError("embeddings contain NaN/inf")
        if not np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-3):
            raise EmbeddingError("embeddings are not L2-normalised")
        return vecs

    # -- cache ----------------------------------------------------------
    def _key(self, kind: str, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}|{kind}|{text}".encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> np.ndarray | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            try:
                vec = np.load(path)
                if vec.shape == (self.expected_dim,):
                    return vec
            except (OSError, ValueError):
                log.warning("corrupt embedding cache entry %s ignored", path.name)
        return None

    def _cache_put(self, key: str, vec: np.ndarray) -> None:
        if self.cache_dir:
            tmp = self.cache_dir / f"{key}.tmp.npy"
            np.save(tmp, vec)
            tmp.replace(self.cache_dir / f"{key}.npy")

    # -- API ------------------------------------------------------------
    def _embed(self, texts: Sequence[str], kind: str, prefix: str = "") -> np.ndarray:
        out: list[np.ndarray | None] = [None] * len(texts)
        todo: list[int] = []
        for i, t in enumerate(texts):
            cached = self._cache_get(self._key(kind, t))
            if cached is not None:
                out[i] = cached
                self.stats["cache_hits"] += 1
            else:
                todo.append(i)
        if todo:
            window_texts: list[str] = []
            owners: list[int] = []
            for i in todo:
                for w in self.tokenizer.windows(prefix + texts[i], overlap=self.window_overlap):
                    window_texts.append(w)
                    owners.append(i)
            vecs = self.validate(self._encode(window_texts))
            self.stats["encoded_texts"] += len(todo)
            self.stats["encoded_windows"] += len(window_texts)
            owners_arr = np.array(owners)
            for i in todo:
                pooled = _normalise(vecs[owners_arr == i].mean(axis=0)).astype(np.float32)
                out[i] = pooled
                self._cache_put(self._key(kind, texts[i]), pooled)
        result = np.vstack(out) if out else np.zeros((0, self.expected_dim), dtype=np.float32)
        return self.validate(result) if len(result) else result

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed passages (no instruction). Returns ``(n, 1024)`` float32, L2-normalised."""
        return self._embed(texts, "doc")

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query with the bge query instruction prefix. Returns ``(1024,)``."""
        return self._embed([query], "query", prefix=QUERY_INSTRUCTION)[0]


# ----------------------------------------------------------------- Node2Vec
def _walks(g: nx.Graph, walk_length: int, num_walks: int, p: float, q: float,
           rng: np.random.Generator) -> list[list[str]]:
    """Second-order biased random walks (node2vec's p/q) over an undirected graph."""
    nodes = sorted(g.nodes)
    walks: list[list[str]] = []
    for _ in range(num_walks):
        for start in rng.permutation(nodes):
            walk = [str(start)]
            while len(walk) < walk_length:
                cur = walk[-1]
                nbrs = sorted(g.neighbors(cur))
                if not nbrs:
                    break
                if len(walk) == 1:
                    walk.append(nbrs[rng.integers(len(nbrs))])
                    continue
                prev = walk[-2]
                w = np.array([1 / p if n == prev else (1.0 if g.has_edge(n, prev) else 1 / q) for n in nbrs])
                walk.append(nbrs[rng.choice(len(nbrs), p=w / w.sum())])
            walks.append(walk)
    return walks


class Node2VecEmbedder:
    """Node2Vec embeddings for the entity graph.

    ``backend='node2vec'`` uses the ``node2vec`` package (needs gensim); ``'svd'`` uses the
    same walks factorised with PPMI + truncated SVD (no extra dependencies); ``'auto'``
    picks ``node2vec`` when importable.
    """

    def __init__(self, dimensions: int = 64, walk_length: int = 20, num_walks: int = 20, p: float = 1.0,
                 q: float = 1.0, window: int = 5, seed: int = 42,
                 backend: Literal["auto", "node2vec", "svd"] = "auto") -> None:
        self.dimensions, self.walk_length, self.num_walks = dimensions, walk_length, num_walks
        self.p, self.q, self.window, self.seed, self.backend = p, q, window, seed, backend
        self.backend_used: str | None = None

    @staticmethod
    def to_undirected(graph: nx.Graph) -> nx.Graph:
        """Collapse a (multi)digraph to a simple undirected graph with string node ids."""
        g = nx.Graph()
        g.add_nodes_from(str(n) for n in graph.nodes)
        g.add_edges_from((str(e[0]), str(e[1])) for e in graph.edges if e[0] != e[1])
        return g

    def fit(self, graph: nx.Graph) -> dict[str, np.ndarray]:
        """Return ``{node_id: vector}`` (L2-normalised, ``dimensions`` long)."""
        g = self.to_undirected(graph)
        if g.number_of_nodes() == 0:
            return {}
        backend = self.backend
        if backend == "auto":
            try:
                import node2vec  # noqa: F401
                backend = "node2vec"
            except ImportError:
                backend = "svd"
        self.backend_used = backend
        vecs = self._fit_node2vec(g) if backend == "node2vec" else self._fit_svd(g)
        return {n: v.astype(np.float32) for n, v in vecs.items()}

    def _fit_node2vec(self, g: nx.Graph) -> dict[str, np.ndarray]:
        from node2vec import Node2Vec

        n2v = Node2Vec(g, dimensions=self.dimensions, walk_length=self.walk_length, num_walks=self.num_walks,
                       p=self.p, q=self.q, workers=1, seed=self.seed, quiet=True)
        model = n2v.fit(window=self.window, min_count=1, batch_words=4, seed=self.seed)
        rng = np.random.default_rng(self.seed)
        return {n: _normalise(model.wv[n] if n in model.wv else rng.normal(size=self.dimensions)) for n in g.nodes}

    def _fit_svd(self, g: nx.Graph) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        order = sorted(g.nodes)
        index = {n: i for i, n in enumerate(order)}
        co = np.zeros((len(order), len(order)))
        for walk in _walks(g, self.walk_length, self.num_walks, self.p, self.q, rng):
            for i, u in enumerate(walk):
                for v in walk[max(0, i - self.window):i]:
                    co[index[u], index[v]] += 1
                    co[index[v], index[u]] += 1
        total = co.sum()
        if total == 0:  # no edges at all: deterministic random vectors
            mat = rng.normal(size=(len(order), self.dimensions))
        else:
            row, col = co.sum(1, keepdims=True), co.sum(0, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                pmi = np.log(co * total / (row * col))
            ppmi = np.nan_to_num(np.maximum(pmi, 0), nan=0.0, posinf=0.0, neginf=0.0)
            u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
            k = min(self.dimensions, len(s))
            mat = np.zeros((len(order), self.dimensions))
            mat[:, :k] = u[:, :k] * np.sqrt(s[:k])
            # isolated nodes have an all-zero row: give them small seeded noise
            zero = ~mat.any(axis=1)
            mat[zero] = rng.normal(size=(int(zero.sum()), self.dimensions))
        mat = _normalise(mat)
        return {n: mat[index[n]] for n in order}


def save_node_vectors(vectors: dict[str, np.ndarray], path: Path | str) -> None:
    """Persist node vectors to ``.npz`` (ids + matrix)."""
    ids = sorted(vectors)
    mat = np.vstack([vectors[i] for i in ids]) if ids else np.zeros((0, 0), dtype=np.float32)
    np.savez(path, ids=np.array(ids, dtype=str), vectors=mat)


def load_node_vectors(path: Path | str) -> dict[str, np.ndarray]:
    """Load vectors written by :func:`save_node_vectors`."""
    data = np.load(path, allow_pickle=False)
    return {str(i): v for i, v in zip(data["ids"], data["vectors"])}
