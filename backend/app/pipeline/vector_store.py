"""Step 5b: ChromaDB (HNSW, cosine) vector store, SQLite chunk store, and BM25 index.

* :class:`VectorStore` - persistent Chroma collection; embeddings are supplied by the caller
  (bge) so Chroma never downloads its own model. Per-practice-area (and per-document)
  metadata filtering is done inside the HNSW query.
* :class:`ChunkStore` - SQLite table keyed by ``chunk_id`` holding full text + provenance, so
  every hit (vector, BM25 or graph) resolves to doc / page / section for citations.
* :class:`BM25Index` - rank_bm25 index built from the same chunks (persisted as JSON; the
  BM25 object is rebuilt on load).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

COLLECTION = "chunks"
HNSW_CONFIG = {"space": "cosine", "ef_construction": 200, "ef_search": 100, "max_neighbors": 16}


def _as_list(value: str | Iterable[str] | None) -> list[str] | None:
    if value is None:
        return None
    return [value] if isinstance(value, str) else list(value)


def flatten_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Make metadata Chroma-safe: no ``None``, lists -> JSON strings."""
    out: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            continue
        out[k] = json.dumps(v) if isinstance(v, (list, dict, set, tuple)) else v
    return out


@dataclass(frozen=True)
class Hit:
    """A ranked retrieval result."""

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]


# ------------------------------------------------------------------ Chroma
class VectorStore:
    """Persistent Chroma collection with HNSW cosine search."""

    def __init__(self, persist_dir: Path | str, collection: str = COLLECTION,
                 hnsw: dict[str, Any] | None = None) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection_name = collection
        self.col = self._client.get_or_create_collection(
            collection, configuration={"hnsw": hnsw or HNSW_CONFIG}, embedding_function=None)

    def __len__(self) -> int:
        return self.col.count()

    def add_chunks(self, chunks: Sequence[Document], embeddings: np.ndarray, batch: int = 256) -> None:
        """Upsert chunks with their embeddings (idempotent by ``chunk_id``)."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self.col.upsert(
                ids=[c.metadata["chunk_id"] for c in part],
                embeddings=np.asarray(embeddings[i:i + batch], dtype=np.float32).tolist(),
                documents=[c.page_content for c in part],
                metadatas=[flatten_metadata(c.metadata) for c in part],
            )

    @staticmethod
    def build_where(practice_area: str | Iterable[str] | None = None,
                    doc_ids: str | Iterable[str] | None = None) -> dict[str, Any] | None:
        """Chroma ``where`` clause for practice-area / document filters."""
        clauses: list[dict[str, Any]] = []
        if (areas := _as_list(practice_area)):
            clauses.append({"practice_area": {"$in": areas}})
        if (docs := _as_list(doc_ids)):
            clauses.append({"doc_id": {"$in": docs}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def query(self, embedding: np.ndarray, k: int = 5, practice_area: str | Iterable[str] | None = None,
              doc_ids: str | Iterable[str] | None = None) -> list[Hit]:
        """Top-``k`` by cosine similarity (``score = 1 - cosine distance``)."""
        n = len(self)
        if n == 0:
            return []
        res = self.col.query(query_embeddings=[np.asarray(embedding, dtype=np.float32).tolist()],
                             n_results=min(k, n), where=self.build_where(practice_area, doc_ids),
                             include=["documents", "metadatas", "distances"])
        return [Hit(i, 1.0 - float(d), doc, dict(m)) for i, doc, m, d in
                zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]

    def delete_doc(self, doc_id: str) -> None:
        """Remove every chunk of a document."""
        self.col.delete(where={"doc_id": doc_id})

    def reset(self) -> None:
        """Drop and recreate the collection."""
        self._client.delete_collection(self.collection_name)
        self.col = self._client.get_or_create_collection(
            self.collection_name, configuration={"hnsw": HNSW_CONFIG}, embedding_function=None)

    def config(self) -> dict[str, Any]:
        """Effective HNSW configuration."""
        return dict(self.col.configuration["hnsw"])


# ------------------------------------------------------------------ SQLite
class ChunkStore:
    """SQLite store: full chunk text + metadata, keyed by ``chunk_id``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()  # LangGraph runs parallel branches in worker threads
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, practice_area TEXT NOT NULL,
            text TEXT NOT NULL, entity_ids TEXT NOT NULL DEFAULT '[]', metadata TEXT NOT NULL)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def __len__(self) -> int:
        with self._lock:
            return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def upsert(self, chunks: Sequence[Document], entity_ids: dict[str, list[str]] | None = None) -> None:
        """Insert/replace chunks; ``entity_ids`` maps chunk_id -> canonical entity ids."""
        entity_ids = entity_ids or {}
        rows = [(c.metadata["chunk_id"], c.metadata["doc_id"], c.metadata.get("practice_area", "unspecified"),
                 c.page_content, json.dumps(entity_ids.get(c.metadata["chunk_id"], [])),
                 json.dumps(c.metadata, default=str)) for c in chunks]
        with self._lock:
            self.db.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?)", rows)
            self.db.commit()

    def get(self, chunk_id: str) -> Document | None:
        with self._lock:
            row = self.db.execute("SELECT text, metadata, entity_ids FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._doc(row) if row else None

    def get_many(self, chunk_ids: Iterable[str]) -> list[Document]:
        """Fetch chunks in the order requested (unknown ids are skipped)."""
        found = [self.get(c) for c in chunk_ids]
        return [d for d in found if d is not None]

    def all(self, practice_area: str | Iterable[str] | None = None) -> list[Document]:
        sql, args = "SELECT text, metadata, entity_ids FROM chunks", []
        if (areas := _as_list(practice_area)):
            sql += f" WHERE practice_area IN ({','.join('?' * len(areas))})"
            args = areas
        with self._lock:
            rows = self.db.execute(sql + " ORDER BY doc_id, rowid", args).fetchall()
        return [self._doc(r) for r in rows]

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            self.db.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.db.commit()

    def doc_ids(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self.db.execute("SELECT DISTINCT doc_id FROM chunks ORDER BY doc_id")]

    def chunk_params(self) -> tuple[set[tuple[int, int]], int]:
        """Distinct ``(chunk_size, chunk_overlap)`` the chunks were built with, and how many chunks do not say
        (indexed before the settings were recorded)."""
        found: set[tuple[int, int]] = set()
        unknown = 0
        with self._lock:
            rows = self.db.execute("SELECT metadata FROM chunks").fetchall()
        for (raw,) in rows:
            m = json.loads(raw)
            if isinstance(m.get("chunk_size"), int) and isinstance(m.get("chunk_overlap"), int):
                found.add((m["chunk_size"], m["chunk_overlap"]))
            else:
                unknown += 1
        return found, unknown

    def sources(self) -> dict[str, dict[str, str | None]]:
        """``source path -> {doc_id, practice_area, filename, sha256}`` of every indexed document (to rebuild from the originals)."""
        out: dict[str, dict[str, str | None]] = {}
        with self._lock:
            rows = self.db.execute("SELECT doc_id, practice_area, metadata FROM chunks").fetchall()
        for doc_id, area, raw in rows:
            m = json.loads(raw)
            if m.get("source"):
                out.setdefault(m["source"], {"doc_id": doc_id, "practice_area": area, "filename": m.get("filename"), "sha256": m.get("file_sha256")})
        return out

    def clear(self) -> None:
        """Delete every chunk."""
        with self._lock:
            self.db.execute("DELETE FROM chunks")
            self.db.commit()

    def chunk_areas(self) -> dict[str, str]:
        """``chunk_id -> practice_area`` without loading any chunk text (cheap on large indexes)."""
        with self._lock:
            return dict(self.db.execute("SELECT chunk_id, practice_area FROM chunks").fetchall())

    @staticmethod
    def _doc(row: tuple[str, str, str]) -> Document:
        meta = json.loads(row[1])
        meta["entity_ids"] = json.loads(row[2])
        return Document(page_content=row[0], metadata=meta)


# -------------------------------------------------------------------- BM25
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def bm25_tokenize(text: str) -> list[str]:
    """Lower-case tokens keeping section numbers (``143a``, ``9.2``) and ids (``ia-kyc-04``) whole."""
    return _TOKEN_RE.findall(text.lower())


class _PositiveIdfBM25(BM25Okapi):
    """BM25 Okapi with Lucene-style idf ``log(1 + (N-df+0.5)/(df+0.5))``.

    The classic idf is zero/negative for terms in half or more of the documents, which on
    small corpora makes common legal terms (``Section 143A``) unmatchable.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


class BM25Index:
    """BM25 (Okapi) over chunk text with practice-area / document filtering."""

    def __init__(self) -> None:
        self.chunk_ids: list[str] = []
        self.meta: list[dict[str, Any]] = []
        self.tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self.chunk_ids)

    @classmethod
    def from_chunks(cls, chunks: Sequence[Document]) -> "BM25Index":
        """Build an index from chunks (same objects that go to the vector store)."""
        idx = cls()
        idx.chunk_ids = [c.metadata["chunk_id"] for c in chunks]
        idx.meta = [{"doc_id": c.metadata.get("doc_id"), "practice_area": c.metadata.get("practice_area")}
                    for c in chunks]
        idx.tokens = [bm25_tokenize(c.page_content) for c in chunks]
        idx._rebuild()
        return idx

    def _rebuild(self) -> None:
        self._bm25 = _PositiveIdfBM25(self.tokens) if self.tokens else None

    def search(self, query: str, k: int = 5, practice_area: str | Iterable[str] | None = None,
               doc_ids: str | Iterable[str] | None = None) -> list[tuple[str, float]]:
        """Top-``k`` ``(chunk_id, score)``; zero-score chunks are omitted."""
        if self._bm25 is None:
            return []
        scores = np.asarray(self._bm25.get_scores(bm25_tokenize(query)))
        areas, docs = _as_list(practice_area), _as_list(doc_ids)
        for i, m in enumerate(self.meta):
            if (areas and m["practice_area"] not in areas) or (docs and m["doc_id"] not in docs):
                scores[i] = -np.inf
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"chunk_ids": self.chunk_ids, "meta": self.meta, "tokens": self.tokens}),
                       encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(cls, path: Path | str) -> "BM25Index":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        idx = cls()
        idx.chunk_ids, idx.meta, idx.tokens = data["chunk_ids"], data["meta"], data["tokens"]
        idx._rebuild()
        return idx
