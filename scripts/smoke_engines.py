"""Smoke test: run each engine once on the sample corpus index and print the result.

    python3 scripts/smoke_engines.py [--qid DEAL-05] [--rerank cross_encoder|llm|none] [--offline-llm]

The LLM comes from the project's .env (LLM_PROVIDER + key + model). Without credentials the script
stops, unless --offline-llm is given: that swaps in a deterministic *extractive stand-in* so the
retrieval/graph/citation plumbing can be exercised; its answers are NOT LLM output.
Requires a built index (python -m app.cli ingest data/raw).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.cli import llm_configured  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.engines import EngineDeps, build_engine, make_state, run_engine  # noqa: E402
from app.evaluation.offline import OfflineExtractiveLLM  # noqa: E402
from app.engines.reranking import CrossEncoderReranker, LLMReranker  # noqa: E402
from app.pipeline.embeddings import BgeEmbedder  # noqa: E402
from app.pipeline.indexer import IndexPaths  # noqa: E402
from app.pipeline.tokenization import BgeTokenizer  # noqa: E402
from app.prompts import get_chat_model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", default="DEAL-05")
    ap.add_argument("--rerank", choices=["cross_encoder", "llm", "none"], default="cross_encoder")
    ap.add_argument("--offline-llm", action="store_true")
    ap.add_argument("--index", default=None)
    args = ap.parse_args()

    settings = get_settings()
    if args.offline_llm:
        llm, llm_name = OfflineExtractiveLLM(), "OFFLINE extractive stand-in (not a real LLM)"
    elif llm_configured(settings):
        llm, llm_name = get_chat_model(settings, temperature=0.0), f"{settings.llm_provider} (configured)"
    else:
        print("No LLM configured: set LLM_PROVIDER + API key + model in .env, or pass --offline-llm.", file=sys.stderr)
        return 2

    gold = json.loads((ROOT / "data/eval/gold.json").read_text())
    q = next(x for x in gold["questions"] if x["qid"] == args.qid)
    paths = IndexPaths(Path(args.index) if args.index else settings.processed_dir)
    embedder = BgeEmbedder(settings.embedding_model, tokenizer=BgeTokenizer(settings.embedding_model), cache_dir=paths.embed_cache)
    reranker = None
    if args.rerank == "cross_encoder":
        reranker = CrossEncoderReranker()
    elif args.rerank == "llm":
        reranker = LLMReranker(llm)
    deps = EngineDeps.from_paths(paths, embedder, llm, reranker)

    print(f"LLM      : {llm_name}\nRerank   : {args.rerank}\nQuestion : [{q['qid']}] {q['question']}\n"
          f"Gold     : {q['ground_truth_answer']}\n")
    gold_units = {(f["doc"], f["section"]) for f in q["facts"]}
    for engine in ("standard", "hyde", "graph"):
        state = make_state(q["question"], engine=engine, practice_area=q["practice_area"], rerank_mode=args.rerank)
        out = run_engine(build_engine(engine, deps), state)
        ctx = [deps.chunks.get(c) for c in out.get("context_chunk_ids", [])]
        covered = {(d.metadata["doc_id"], u[1]) for d in ctx if d for u in gold_units if u[0] == d.metadata["doc_id"]
                   and u[1] in [d.metadata.get("section"), *d.metadata.get("sections", [])]}
        t = out["timings"]
        print(f"=== {engine.upper()} ===")
        print(f"timings ms: retrieval={t['retrieval_ms']:.0f} graph_traversal={t['graph_traversal_ms']:.0f} "
              f"llm={t['llm_ms']:.0f} total={t['total_ms']:.0f} (other={t['other_ms']:.0f})")
        print("nodes     :", " > ".join(f"{e['node']}[{e['status']} {e['duration_ms']:.0f}ms]" for e in out["events"]))
        print(f"iterations: {out['iteration']} (hops={out['graph_hops']}) linked={out['linked_entities']}")
        print(f"context   : {[ (deps.chunks.get(c).metadata['doc_id'].replace('SAMPLE_',''), deps.chunks.get(c).metadata.get('section')) for c in out['context_chunk_ids']]}")
        print(f"gold units covered by context: {len({(d, s) for d, s in gold_units if (d, s) in covered})}/{len(gold_units)} (single-question sanity check, not a KPI)")
        print(f"citations : {[c.tag for c in out['citations']]}  warnings: {out['citation_warnings']}")
        print(f"errors    : {out['errors']}\nANSWER:\n{out['answer']}\nGAPS: {out['gaps']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
