"""Production wiring: build the :class:`AppContext` from settings and run uvicorn.

    python -m app.cli serve [--host 127.0.0.1] [--port 8000] [--offline-llm] [--index DIR]

Without an LLM key (and without ``--offline-llm``) the server still starts: ingestion, graph, workflow,
hyperparameter and KPI endpoints work, and chat / benchmark answer ``503 llm_not_configured``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI

from app.api.context import AppContext
from app.api.main import create_app
from app.config import PROJECT_ROOT, Settings, get_settings
from app.pipeline.indexer import IndexPaths

log = logging.getLogger("api")
DEFAULT_GOLD = PROJECT_ROOT / "data" / "eval" / "gold.json"


def build_context(settings: Settings, *, index_dir: Path | None = None, offline_llm: bool = False,
                  extractor_kind: str = "auto", rerank_mode: str = "cross_encoder",
                  gold_path: Path | None = None, results_dir: Path | None = None) -> AppContext:
    """Real components: bge-large embedder, extractor (LLM or heuristic), LLM (or offline stand-in), reranker."""
    from app.cli import build_extractor, llm_configured
    from app.engines.reranking import CrossEncoderReranker
    from app.pipeline.embeddings import BgeEmbedder, Node2VecEmbedder
    from app.pipeline.tokenization import BgeTokenizer
    from app.prompts import get_chat_model

    paths = IndexPaths(index_dir or settings.processed_dir)
    tokenizer = BgeTokenizer(settings.embedding_model)
    if llm_configured(settings):
        llm, offline = get_chat_model(settings, temperature=0.0), False
    elif offline_llm:
        from app.evaluation.offline import OfflineExtractiveLLM

        llm, offline = OfflineExtractiveLLM(), True
        log.warning("serving with the OFFLINE extractive stand-in: answers are not LLM output")
    else:
        llm, offline = None, False
        log.warning("no LLM configured: /chat and /benchmark/run will answer 503")
    return AppContext(
        paths,
        embedder=BgeEmbedder(settings.embedding_model, tokenizer=tokenizer, cache_dir=paths.embed_cache),
        extractor=build_extractor(extractor_kind, settings, paths.extraction_cache),
        tokenizer=tokenizer, llm=llm, reranker=CrossEncoderReranker() if rerank_mode == "cross_encoder" else None,
        node2vec=Node2VecEmbedder(dimensions=64), gold_path=gold_path or DEFAULT_GOLD,
        results_dir=results_dir or PROJECT_ROOT / "data" / "eval" / "results", offline=offline,
        default_rerank=rerank_mode)


def create_default_app() -> FastAPI:
    """uvicorn factory (``--factory``); configuration comes from env vars so reload/workers work.

    ``API_INDEX_DIR`` (index directory), ``API_OFFLINE_LLM=1``, ``API_RERANK`` (cross_encoder|none),
    ``API_EXTRACTOR`` (auto|llm|heuristic: who extracts entities when documents are ingested or re-indexed).
    """
    index = os.environ.get("API_INDEX_DIR")
    ctx = build_context(get_settings(), index_dir=Path(index) if index else None,
                        offline_llm=os.environ.get("API_OFFLINE_LLM") == "1",
                        rerank_mode=os.environ.get("API_RERANK", "cross_encoder"),
                        extractor_kind=os.environ.get("API_EXTRACTOR", "auto"),
                        results_dir=Path(os.environ["API_RESULTS_DIR"]) if os.environ.get("API_RESULTS_DIR") else None)
    return create_app(ctx)


def serve(host: str, port: int, *, index_dir: Path | None, offline_llm: bool, rerank_mode: str,
          results_dir: Path | None = None, extractor: str = "auto", log_level: str = "info") -> None:
    """Run the API with uvicorn (single process: jobs, toggles and selection live in memory)."""
    import uvicorn

    logging.basicConfig(level=log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if index_dir:
        os.environ["API_INDEX_DIR"] = str(index_dir)
    if results_dir:
        os.environ["API_RESULTS_DIR"] = str(results_dir)
    os.environ["API_OFFLINE_LLM"] = "1" if offline_llm else "0"
    os.environ["API_RERANK"] = rerank_mode
    os.environ["API_EXTRACTOR"] = extractor
    uvicorn.run("app.api.server:create_default_app", factory=True, host=host, port=port, log_level=log_level)
