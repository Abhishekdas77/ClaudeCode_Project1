"""Command line interface.

    python -m app.cli ingest data/raw [--practice-area tax] [--extractor auto|llm|heuristic]
    python -m app.cli benchmark --run-id X [--limit 6] [--engines standard,hyde,graph] [--offline-llm]
    python -m app.cli serve [--host 127.0.0.1] [--port 8000] [--index DIR] [--extractor heuristic] [--offline-llm]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from app.config import PROJECT_ROOT, Settings, get_settings
from app.pipeline.embeddings import BgeEmbedder, Node2VecEmbedder
from app.pipeline.indexer import IndexPaths, IndexStats, Indexer
from app.pipeline.tokenization import BgeTokenizer


def llm_configured(settings: Settings) -> bool:
    """True if the selected provider has both an API key and a model name."""
    if settings.llm_provider == "anthropic":
        return bool(settings.anthropic_api_key and settings.anthropic_model)
    return bool(settings.openai_api_key and settings.openai_model)


def build_extractor(kind: str, settings: Settings, cache_dir: Path):
    """Create the entity-relation extractor (``auto`` = LLM if configured, else heuristic)."""
    if kind == "auto":
        kind = "llm" if llm_configured(settings) else "heuristic"
    if kind == "heuristic":
        from app.pipeline.heuristic_extraction import HeuristicExtractor

        return HeuristicExtractor()
    from app.pipeline.entity_extraction import EntityRelationExtractor
    from app.prompts import get_chat_model

    model = (settings.anthropic_model if settings.llm_provider == "anthropic" else settings.openai_model) or "unknown"
    return EntityRelationExtractor(get_chat_model(settings, temperature=0.0), cache_dir=cache_dir,
                                   model_name=f"{settings.llm_provider}:{model}")


def format_stats(s: IndexStats) -> str:
    """Human-readable run summary."""
    lines = [
        "== ingestion summary ==",
        f"files ingested        : {s.files}" + (f"  (skipped: {', '.join(s.skipped_files)})" if s.skipped_files else ""),
        f"documents             : {s.documents}",
        f"chunks                : {s.chunks}",
        f"avg tokens / chunk    : {s.avg_tokens_per_chunk}  (max {s.max_tokens_per_chunk}, "
        f"{s.chunks_over_510_tokens} over the 510-token embedding limit -> windowed)",
        f"entities              : {s.entities}  {s.entity_types}",
        f"relations             : {s.relations}  {s.relation_types}",
        f"extractor             : {s.extractor}" + (f"  (errors: {s.extraction_errors})" if s.extraction_errors else ""),
        f"node2vec              : {s.node2vec_backend or 'off'}  ({s.node2vec_nodes} node vectors)",
        f"index totals          : {s.totals}",
        f"timings (s)           : {s.timings_s}",
    ]
    return "\n".join(lines)


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    paths = IndexPaths(Path(args.out) if args.out else settings.processed_dir)
    tokenizer = BgeTokenizer(settings.embedding_model)
    extractor = build_extractor(args.extractor, settings, paths.extraction_cache)
    indexer = Indexer(
        paths,
        embedder=BgeEmbedder(settings.embedding_model, tokenizer=tokenizer, cache_dir=paths.embed_cache,
                             batch_size=args.batch_size),
        extractor=extractor, tokenizer=tokenizer,
        node2vec=None if args.no_node2vec else Node2VecEmbedder(dimensions=args.node2vec_dim),
        hyperparams=settings.hyperparams.with_overrides(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap),
    )
    try:
        stats = indexer.ingest(args.path, practice_area=args.practice_area)
    finally:
        indexer.close()
    print(json.dumps(stats.as_dict(), indent=2) if args.json else format_stats(stats))
    return 1 if stats.files == 0 else 0


def open_deps(settings: Settings, index: Path | None, llm, rerank_mode: str):
    """Open the on-disk index with the real bge embedder (and reranker) for the engines."""
    from app.engines import EngineDeps
    from app.engines.reranking import CrossEncoderReranker, LLMReranker

    paths = IndexPaths(index or settings.processed_dir)
    embedder = BgeEmbedder(settings.embedding_model, tokenizer=BgeTokenizer(settings.embedding_model),
                           cache_dir=paths.embed_cache)
    reranker = {"cross_encoder": lambda: CrossEncoderReranker(), "llm": lambda: LLMReranker(llm)}.get(rerank_mode, lambda: None)()
    return EngineDeps.from_paths(paths, embedder, llm, reranker)


def cmd_benchmark(args: argparse.Namespace) -> int:
    from app.evaluation.faithfulness import LexicalJudge, LLMDecomposer, LLMJudge, SentenceDecomposer
    from app.evaluation.gold import load_gold, select_questions
    from app.evaluation.offline import OfflineExtractiveLLM
    from app.evaluation.runner import BenchmarkRunner, format_report, safe_run_id, save_results
    from app.prompts import get_chat_model

    settings = get_settings()
    run_id = safe_run_id(args.run_id)
    if args.offline_llm:
        llm, judge, decomposer, mode = OfflineExtractiveLLM(), LexicalJudge(), SentenceDecomposer(), "offline"
    elif llm_configured(settings):
        llm = get_chat_model(settings, temperature=0.0)
        judge, decomposer, mode = LLMJudge(llm), LLMDecomposer(llm), "llm"
    else:
        print("No LLM configured (set LLM_PROVIDER + API key + model in .env). Use --offline-llm for a plumbing-only "
              "run with an extractive stand-in and a lexical proxy judge.", file=sys.stderr)
        return 2
    gold = load_gold(args.gold or PROJECT_ROOT / "data" / "eval" / "gold.json")
    questions = select_questions(gold.questions, args.limit)
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    deps = open_deps(settings, Path(args.index) if args.index else None, llm, args.rerank)
    runner = BenchmarkRunner(deps, gold, decomposer, judge, engines=engines, rerank_mode=args.rerank,
                             concurrency=args.concurrency, warmup=args.warmup, llm_mode=mode,
                             hyperparams=settings.hyperparams)
    result = runner.run(questions, run_id, progress=lambda m: print(m, file=sys.stderr), limit=args.limit)
    path = save_results(result, Path(args.out) if args.out else PROJECT_ROOT / "data" / "eval" / "results")
    print(format_report(result))
    print(f"\nresults written to {path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from app.api.server import serve

    serve(args.host, args.port, index_dir=Path(args.index) if args.index else None, offline_llm=args.offline_llm,
          rerank_mode=args.rerank, results_dir=Path(args.results) if args.results else None, extractor=args.extractor)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="app.cli", description="multi-rag-benchmark command line")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="ingest a file or directory and build the indexes")
    ing.add_argument("path", help="file or directory (e.g. data/raw)")
    ing.add_argument("--practice-area", choices=["tax", "grc", "deal"],
                     help="for a directory: only files of this area (or with no area in the name, which are "
                          "tagged with it); for a single file: tag it with this area")
    ing.add_argument("--out", help="processed-data directory (default: data/processed)")
    ing.add_argument("--extractor", choices=["auto", "llm", "heuristic"], default="auto",
                     help="auto = LLM if LLM_PROVIDER keys are configured, else the offline heuristic extractor")
    ing.add_argument("--chunk-size", type=int, help="override chunk_size (default 600)")
    ing.add_argument("--chunk-overlap", type=int, help="override chunk_overlap (default 60)")
    ing.add_argument("--batch-size", type=int, default=32)
    ing.add_argument("--no-node2vec", action="store_true")
    ing.add_argument("--node2vec-dim", type=int, default=64)
    ing.add_argument("--json", action="store_true", help="print stats as JSON")
    ing.set_defaults(func=cmd_ingest)

    bm = sub.add_parser("benchmark", help="run the engines over the gold set and compute the 4 KPIs")
    bm.add_argument("--run-id", required=True, help="result file name: data/eval/results/<run-id>.json")
    bm.add_argument("--limit", type=int, help="stratified sample of N questions (cheap dry run)")
    bm.add_argument("--engines", default="standard,hyde,graph")
    bm.add_argument("--concurrency", type=int, default=1, help="parallel runs (>1 inflates latency)")
    bm.add_argument("--warmup", type=int, default=1, help="questions run and discarded per engine before scoring")
    bm.add_argument("--rerank", choices=["cross_encoder", "llm", "none"], default="cross_encoder")
    bm.add_argument("--gold", help="gold json (default data/eval/gold.json)")
    bm.add_argument("--index", help="processed-data directory (default data/processed)")
    bm.add_argument("--out", help="results directory (default data/eval/results)")
    bm.add_argument("--offline-llm", action="store_true",
                    help="plumbing-only run: extractive stand-in LLM + lexical proxy judge (not LLM quality)")
    bm.set_defaults(func=cmd_benchmark)

    sv = sub.add_parser("serve", help="run the FastAPI server (CORS for the Vite dev server on :5173)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--index", help="processed-data directory (default data/processed)")
    sv.add_argument("--results", help="benchmark results directory (default data/eval/results)")
    sv.add_argument("--rerank", choices=["cross_encoder", "none"], default="cross_encoder")
    sv.add_argument("--extractor", choices=["auto", "llm", "heuristic"], default="auto",
                    help="entity extraction on upload / re-index: auto = the LLM when one is configured (slower, costs credits), "
                         "else the offline heuristic")
    sv.add_argument("--offline-llm", action="store_true",
                    help="plumbing-only: extractive stand-in instead of an LLM (only used when no LLM key is configured)")
    sv.set_defaults(func=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
