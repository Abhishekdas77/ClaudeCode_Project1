"""Step 5c/6: orchestrate steps 1-5 and build the dual index.

    load (1) -> chunk (2) -> extract entities/relations (2) -> normalise (3)
      -> dense embeddings + Node2Vec (4) -> vector HNSW + BM25 + graph adjacency (5)

Dual index: the Chroma/BM25 side answers "which chunks look relevant"; the graph side stores
``Entity -[relation]-> Target`` adjacency. A chunk <-> entity mapping (graph node ``chunk_ids``
plus ``entity_ids`` on each stored chunk) lets graph hits resolve back to citable chunks.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import networkx as nx
import numpy as np
from langchain_core.documents import Document

from app.config import Hyperparams, get_settings
from app.pipeline.chunking import chunk_documents
from app.pipeline.embeddings import BgeEmbedder, Node2VecEmbedder, load_node_vectors, save_node_vectors
from app.pipeline.entity_extraction import ChunkExtraction
from app.pipeline.graph_store import GraphStore, NetworkXGraphStore
from app.pipeline.ingestion import SUPPORTED_SUFFIXES, infer_practice_area, load_file
from app.pipeline.tokenization import BgeTokenizer, EntityRegistry, normalise_extractions
from app.pipeline.vector_store import BM25Index, ChunkStore, Hit, VectorStore

log = logging.getLogger(__name__)


Progress = Callable[[dict[str, Any]], None]


class Extractor(Protocol):
    """Anything that turns chunks into per-chunk extractions."""

    def extract_chunks(self, chunks: Sequence[Document]) -> list[ChunkExtraction]: ...


@dataclass
class IndexPaths:
    """On-disk layout under ``root`` (default ``data/processed``)."""

    root: Path

    @property
    def chroma(self) -> Path: return self.root / "chroma"
    @property
    def chunks_db(self) -> Path: return self.root / "chunks.sqlite"
    @property
    def graph(self) -> Path: return self.root / "graph.json"
    @property
    def node2vec(self) -> Path: return self.root / "node2vec.npz"
    @property
    def bm25(self) -> Path: return self.root / "bm25.json"
    @property
    def embed_cache(self) -> Path: return self.root / "embed_cache"
    @property
    def extraction_cache(self) -> Path: return self.root / "extraction_cache"


@dataclass
class IndexStats:
    """Summary of one ingestion run (+ totals in the index afterwards)."""

    files: int = 0
    documents: int = 0
    chunks: int = 0
    avg_tokens_per_chunk: float = 0.0
    max_tokens_per_chunk: int = 0
    chunks_over_510_tokens: int = 0
    entities: int = 0
    relations: int = 0
    extraction_errors: int = 0
    extractor: str = ""
    embedder_cache_hits: int = 0
    node2vec_backend: str | None = None
    node2vec_nodes: int = 0
    totals: dict[str, int] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    skipped_files: list[str] = field(default_factory=list)
    entity_types: dict[str, int] = field(default_factory=dict)
    relation_types: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Indexer:
    """Builds and updates the dual index from files."""

    def __init__(
        self,
        paths: IndexPaths,
        *,
        embedder: BgeEmbedder,
        extractor: Extractor,
        tokenizer: BgeTokenizer | None = None,
        registry_factory: Any = EntityRegistry.from_json,
        node2vec: Node2VecEmbedder | None = None,
        hyperparams: Hyperparams | None = None,
        graph_store: GraphStore | None = None,
    ) -> None:
        self.paths = paths
        paths.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.extractor = extractor
        self.tokenizer = tokenizer or BgeTokenizer()
        self.registry_factory = registry_factory
        self.node2vec = node2vec
        self.hp = hyperparams or get_settings().hyperparams
        self.vectors = VectorStore(paths.chroma)
        self.chunk_store = ChunkStore(paths.chunks_db)
        self.graph = graph_store or NetworkXGraphStore()
        if paths.graph.exists() and isinstance(self.graph, NetworkXGraphStore):
            self.graph.load(paths.graph)
        self.bm25 = BM25Index()

    # ------------------------------------------------------------------ run
    def collect_files(self, path: Path | str, practice_area: str | None = None) -> tuple[list[Path], list[str]]:
        """Resolve a file/dir to ingestable files.

        With ``practice_area`` set on a directory, files whose *name* implies a different area
        are skipped (reported), and files with no area in their name are tagged with it.
        """
        p = Path(path)
        cands = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.is_file())
        keep: list[Path] = []
        skipped: list[str] = []
        for f in cands:
            if f.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            inferred = infer_practice_area(f)
            if practice_area and p.is_dir() and inferred not in ("unspecified", practice_area):
                skipped.append(f.name)
                continue
            keep.append(f)
        return keep, skipped

    def ingest(self, path: Path | str, practice_area: str | None = None, progress: "Progress | None" = None,
               **load_kwargs: Any) -> IndexStats:
        """Ingest a file or directory (see :meth:`collect_files`) and (re)build indexes."""
        files, skipped = self.collect_files(path, practice_area)
        return self.ingest_files(files, practice_area, progress=progress, skipped=skipped, **load_kwargs)

    def ingest_files(self, files: Sequence[Path], practice_area: str | None = None,
                     progress: "Progress | None" = None, skipped: Sequence[str] = (),
                     rebuild: bool = False, areas: "dict[Path, str | None] | None" = None,
                     **load_kwargs: Any) -> IndexStats:
        """Ingest explicit files (every file gets ``practice_area`` when given).

        ``rebuild=True`` replaces the WHOLE index with what these files produce: the graph, vectors, chunks and
        BM25 are recreated (not merged), so nothing stale from an earlier chunking survives. Nothing is replaced if
        loading, chunking, extraction or embedding fails. ``areas`` gives a per-file practice area (overrides
        ``practice_area``).

        ``progress`` receives dicts ``{step, name, status, done, total, detail}`` for the pipeline steps
        1 ingestion, 2 chunk + extract, 3 normalise, 4 embed (+ Node2Vec), 5 dual index.
        """
        stats, t0 = IndexStats(), time.perf_counter()
        stats.skipped_files = list(skipped)
        stats.files = len(files)
        emit = progress or (lambda _e: None)

        def step(n: int, name: str, status: str, done: int | None = None, total: int | None = None, **detail: Any) -> None:
            emit({"step": n, "name": name, "status": status, "done": done, "total": total, "detail": detail})

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            stats.timings_s[name] = round(now - since, 3)
            return now

        graph_backup = self.graph.to_networkx().copy() if isinstance(self.graph, NetworkXGraphStore) else None
        if rebuild and isinstance(self.graph, NetworkXGraphStore):
            self.graph.restore(nx.MultiDiGraph())  # start from an empty graph; the backup above undoes this on failure
        try:
            t = time.perf_counter()
            step(1, "ingestion", "running", 0, len(files))
            docs: list[Document] = []
            for i, f in enumerate(files, start=1):
                try:
                    docs.extend(load_file(f, practice_area=(areas or {}).get(f, practice_area), **load_kwargs))
                except Exception:
                    log.exception("failed to load %s", f)
                    stats.skipped_files.append(f.name)
                step(1, "ingestion", "running", i, len(files), file=f.name)
            stats.documents = len({d.metadata["doc_id"] for d in docs})
            step(1, "ingestion", "done", len(files), len(files), documents=stats.documents, pages_or_parts=len(docs))
            t = lap("1_load", t)

            step(2, "chunk_and_extract", "running", 0, None, phase="chunking")
            chunks = chunk_documents(docs, self.hp, self.tokenizer)
            toks = [c.metadata["token_count"] for c in chunks]
            stats.chunks = len(chunks)
            stats.avg_tokens_per_chunk = round(float(np.mean(toks)), 1) if toks else 0.0
            stats.max_tokens_per_chunk = max(toks, default=0)
            stats.chunks_over_510_tokens = sum(n > self.tokenizer.max_content_tokens for n in toks)
            t = lap("2_chunk", t)
            extractions: list[ChunkExtraction] = []
            for i in range(0, len(chunks), 8):  # batches, so progress is observable
                extractions += self.extractor.extract_chunks(chunks[i:i + 8])
                step(2, "chunk_and_extract", "running", min(i + 8, len(chunks)), len(chunks), phase="extraction")
            stats.extractor = getattr(self.extractor, "model_name", type(self.extractor).__name__)
            stats.extraction_errors = sum(1 for e in extractions if e.error)
            step(2, "chunk_and_extract", "done", len(chunks), len(chunks), chunks=len(chunks),
                 extraction_errors=stats.extraction_errors, extractor=stats.extractor)
            t = lap("2_extract", t)

            step(3, "normalise", "running")
            graph = normalise_extractions([e for e in extractions if not e.error], self.registry_factory())
            stats.entities, stats.relations = len(graph.entities), len(graph.relations)
            for e in graph.entities:
                stats.entity_types[e["type"]] = stats.entity_types.get(e["type"], 0) + 1
            for r in graph.relations:
                stats.relation_types[r.relation] = stats.relation_types.get(r.relation, 0) + 1
            entity_ids: dict[str, list[str]] = defaultdict(list)
            for e in graph.entities:
                for m in e["mentions"]:
                    if e["entity_id"] not in entity_ids[m["chunk_id"]]:
                        entity_ids[m["chunk_id"]].append(e["entity_id"])
            step(3, "normalise", "done", entities=stats.entities, relations=stats.relations)
            t = lap("3_normalise", t)

            step(4, "embed", "running", 0, len(chunks), phase="dense_embeddings")
            parts = []
            for i in range(0, len(chunks), 16):
                parts.append(self.embedder.embed_documents([c.page_content for c in chunks[i:i + 16]]))
                step(4, "embed", "running", min(i + 16, len(chunks)), len(chunks), phase="dense_embeddings")
            vecs = np.vstack(parts) if parts else np.zeros((0, 1024))
            stats.embedder_cache_hits = self.embedder.stats["cache_hits"]
            t = lap("4_embed_chunks", t)
            self.graph.add_graph(graph)  # in memory; persisted in step 5 (restored on failure below)
            if self.node2vec is not None and isinstance(self.graph, NetworkXGraphStore):
                step(4, "embed", "running", len(chunks), len(chunks), phase="node2vec")
                nv = self.node2vec.fit(self.graph.to_networkx())
                save_node_vectors(nv, self.paths.node2vec)
                stats.node2vec_backend, stats.node2vec_nodes = self.node2vec.backend_used, len(nv)
            step(4, "embed", "done", len(chunks), len(chunks), node2vec=stats.node2vec_backend)
            t = lap("4_node2vec", t)

            step(5, "dual_index", "running")
            if rebuild:
                self.vectors.reset()
                self.chunk_store.clear()
            for doc_id in {c.metadata["doc_id"] for c in chunks}:  # re-ingest replaces old chunks
                self.vectors.delete_doc(doc_id)
                self.chunk_store.delete_doc(doc_id)
            if chunks:
                self.vectors.add_chunks(chunks, vecs)
            self.chunk_store.upsert(chunks, entity_ids)
            self.bm25 = BM25Index.from_chunks(self.chunk_store.all())
            if isinstance(self.graph, NetworkXGraphStore):
                self.graph.save(self.paths.graph)
            self.bm25.save(self.paths.bm25)
            gstats = self.graph.stats()
            stats.totals = {"chunks": len(self.chunk_store), "vectors": len(self.vectors), "bm25": len(self.bm25),
                            "entities": gstats["nodes"], "relations": gstats["edges"]}
            step(5, "dual_index", "done", **stats.totals)
            lap("5_index", t)
        except Exception:
            if graph_backup is not None and isinstance(self.graph, NetworkXGraphStore):
                self.graph.restore(graph_backup)  # undo the in-memory merge
            raise
        stats.timings_s["total"] = round(time.perf_counter() - t0, 3)
        return stats

    # -------------------------------------------------------------- queries
    def load_bm25(self) -> BM25Index:
        """Load the persisted BM25 index (rebuilt from the chunk store if missing)."""
        self.bm25 = BM25Index.load(self.paths.bm25) if self.paths.bm25.exists() else BM25Index.from_chunks(self.chunk_store.all())
        return self.bm25

    def graph_hits_to_chunks(self, node_ids: Iterable[str], k: int = 10,
                             practice_area: str | None = None) -> list[tuple[Document, int]]:
        """Resolve graph nodes back to chunks: ``(chunk, support)`` ranked by how many of the
        nodes (and their incident-edge evidence) point at each chunk."""
        out: list[tuple[Document, int]] = []
        for cid, support in self.graph.chunks_for_nodes(node_ids).items():
            doc = self.chunk_store.get(cid)
            if doc and (practice_area is None or doc.metadata.get("practice_area") == practice_area):
                out.append((doc, support))
        return out[:k]

    def vector_search(self, query: str, k: int = 5, practice_area: str | None = None) -> list[Hit]:
        """Dense search with the query instruction prefix."""
        return self.vectors.query(self.embedder.embed_query(query), k, practice_area)

    def close(self) -> None:
        self.chunk_store.close()
