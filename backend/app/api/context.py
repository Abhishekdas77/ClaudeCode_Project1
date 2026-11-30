"""Application context: indexes, LLM, parameters, toggles, selection, jobs and run history."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import Hyperparams
from app.engines import EngineDeps
from app.pipeline.indexer import IndexPaths, Indexer

log = logging.getLogger("api")


class RunParams(BaseModel):
    """Global defaults for the UI Tab 4 (hyperparameters + retrieval knobs)."""

    hyperparams: Hyperparams = Field(default_factory=Hyperparams)
    top_k: int = Field(5, ge=1, le=50)
    rerank_top_n: int = Field(5, ge=1, le=20)
    rerank_mode: Literal["cross_encoder", "llm", "none"] = "cross_encoder"
    max_iterations: int = Field(2, ge=0, le=5)
    min_evidence_chunks: int = Field(2, ge=1, le=20)


class Job:
    """A background task with a replayable event log (for SSE)."""

    def __init__(self, kind: str, job_id: str | None = None) -> None:
        self.id, self.kind = job_id or uuid.uuid4().hex[:12], kind
        self.status, self.result, self.error = "queued", None, None
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.meta: dict[str, Any] = {}
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    @property
    def finished(self) -> bool:
        return self.status in ("done", "error")

    def emit(self, type_: str, data: Any) -> None:
        with self._lock:
            self._events.append({"seq": len(self._events) + 1, "type": type_, "data": data,
                                 "ts": datetime.now(timezone.utc).isoformat()})

    def snapshot_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def finish(self, result: Any) -> None:
        self.result = result
        self.emit("done", result)
        self.status = "done"  # after the event: SSE readers stop only when status is final

    def fail(self, code: str, message: str) -> None:
        self.error = {"code": code, "message": message}
        self.emit("error", self.error)
        self.status = "error"

    def summary(self) -> dict[str, Any]:
        steps: dict[int, dict[str, Any]] = {}
        for e in self.snapshot_events():
            if e["type"] == "step":
                steps[e["data"]["step"]] = e["data"]
        return {"job_id": self.id, "kind": self.kind, "status": self.status, "created_at": self.created_at,
                "steps": [steps[k] for k in sorted(steps)], "result": self.result, "error": self.error, **self.meta}


@dataclass
class Selection:
    node_ids: list[str] = field(default_factory=list)
    edge_ids: list[str] = field(default_factory=list)
    apply_to_retrieval: bool = True


class AppContext:
    """Everything the routes share. Build with fakes in tests, with real components in production."""

    def __init__(
        self,
        paths: IndexPaths,
        *,
        embedder: Any,
        extractor: Any,
        tokenizer: Any,
        llm: Any | None,
        reranker: Any | None = None,
        node2vec: Any | None = None,
        gold_path: Path | None = None,
        results_dir: Path | None = None,
        offline: bool = False,
        cors_origins: list[str] | None = None,
        max_upload_mb: int = 50,
        max_request_mb: int = 200,
        chat_timeout_s: float = 300.0,
        default_rerank: str = "cross_encoder",
    ) -> None:
        self.paths = paths
        paths.root.mkdir(parents=True, exist_ok=True)
        self.embedder, self.extractor, self.tokenizer = embedder, extractor, tokenizer
        self.llm, self.reranker, self.node2vec = llm, reranker, node2vec
        self.gold_path, self.results_dir = gold_path, results_dir or paths.root / "results"
        self.offline, self.max_upload_bytes = offline, max_upload_mb * 1024 * 1024
        self.max_request_bytes, self.chat_timeout_s = max_request_mb * 1024 * 1024, chat_timeout_s
        self.cors_origins = cors_origins or ["http://localhost:5173", "http://127.0.0.1:5173"]
        self.upload_dir = paths.root / "uploads"
        self.jobs: dict[str, Job] = {}
        self.ingest_lock, self.benchmark_lock = threading.Lock(), threading.Lock()
        self.compare_lock = threading.Lock()
        self._lock = threading.RLock()
        self.toggles: dict[str, dict[str, bool]] = {"nodes": {}, "edges": {}}
        self.selection = Selection()
        self.history: deque[dict[str, Any]] = deque(maxlen=5000)
        self._indexer: Indexer | None = None
        self._deps: EngineDeps | None = None
        self.params = self._load_params(default_rerank)
        self._load_history()

    # ------------------------------------------------------------- params
    @property
    def _params_path(self) -> Path:
        return self.paths.root / "params.json"

    def _load_params(self, default_rerank: str) -> RunParams:
        if self._params_path.exists():
            try:
                return RunParams.model_validate_json(self._params_path.read_text(encoding="utf-8"))
            except Exception:
                log.warning("ignoring unreadable params.json")
        return RunParams(rerank_mode=default_rerank if self.reranker or default_rerank == "none" else "none")  # type: ignore[arg-type]

    def save_params(self, params: RunParams) -> None:
        with self._lock:
            self.params = params
            self._params_path.write_text(params.model_dump_json(indent=2), encoding="utf-8")

    def index_state(self) -> dict[str, Any]:
        """What chunk settings the index was built with, read from the chunks themselves.

        ``state``: ``none`` (empty index), ``ok`` (one setting), ``mixed`` (documents indexed under different
        settings) or ``unknown`` (chunks from before the settings were recorded).
        """
        store = self.indexer.chunk_store
        found, unknown = store.chunk_params()
        n = len(store)
        values = [{"chunk_size": a, "chunk_overlap": b} for a, b in sorted(found)]
        state = "none" if n == 0 else "unknown" if unknown and not found else "mixed" if unknown or len(found) > 1 else "ok"
        return {"state": state, "chunks": n, "unknown_chunks": unknown, "values": values}

    # ------------------------------------------------------------ indexes
    @property
    def indexer(self) -> Indexer:
        with self._lock:
            if self._indexer is None:
                self._indexer = Indexer(self.paths, embedder=self.embedder, extractor=self.extractor,
                                        tokenizer=self.tokenizer, node2vec=self.node2vec,
                                        hyperparams=self.params.hyperparams)
            return self._indexer

    def deps(self) -> EngineDeps:
        """Engine dependencies (cached; rebuilt after ingestion)."""
        with self._lock:
            if self._deps is None:
                self._deps = EngineDeps.from_indexer(self.indexer, self.llm, self.reranker)
            return self._deps

    def invalidate_deps(self) -> None:
        with self._lock:
            self._deps = None

    # --------------------------------------------------------------- jobs
    def new_job(self, kind: str, job_id: str | None = None) -> Job:
        job = Job(kind, job_id)
        with self._lock:
            self.jobs[job.id] = job
            if len(self.jobs) > 200:  # bound memory: drop the oldest finished jobs
                for jid in [j for j, x in self.jobs.items() if x.finished][:50]:
                    self.jobs.pop(jid, None)
        return job

    # ------------------------------------------------------------ history
    @property
    def _history_path(self) -> Path:
        return self.paths.root / "runs.jsonl"

    def _load_history(self) -> None:
        if self._history_path.exists():
            for line in self._history_path.read_text(encoding="utf-8").splitlines()[-5000:]:
                try:
                    self.history.append(json.loads(line))
                except ValueError:
                    continue

    def record_run(self, record: dict[str, Any]) -> None:
        """Keep run metrics (never the question or answer text) in memory and in runs.jsonl."""
        record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
        with self._lock:
            self.history.append(record)
            with self._history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    def close(self) -> None:
        if self._indexer is not None:
            self._indexer.close()
