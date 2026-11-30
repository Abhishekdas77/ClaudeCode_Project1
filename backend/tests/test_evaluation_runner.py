"""Runner and `benchmark` CLI tests (mini corpus, scripted LLM, lexical judge)."""

import asyncio
import json
import threading
import time

import pytest

from app import cli
from app.evaluation.faithfulness import LexicalJudge, SentenceDecomposer
from app.evaluation.runner import BenchmarkRunner, format_report, safe_run_id, save_results

ENGINES = ["standard", "hyde", "graph"]


@pytest.fixture
def runner(mini_deps, mini_gold):
    return BenchmarkRunner(mini_deps, mini_gold, SentenceDecomposer(), LexicalJudge(), engines=ENGINES,
                           rerank_mode="none", warmup=0, llm_mode="offline")


@pytest.fixture
def result(runner, mini_gold):
    return runner.run(mini_gold.questions, "t1", limit=None)


# ------------------------------------------------------------------ one run
def test_run_one_computes_all_four_kpis(runner, mini_gold) -> None:
    row = runner.run_one(mini_gold.questions[0], "graph")
    assert row["qid"] == "Q1" and row["engine"] == "graph" and row["type"] == "simple_keyword" and row["area"] == "tax"
    assert row["recall"] == 1.0 and row["recall_candidates"] >= row["recall"]
    assert row["faithfulness"] is not None and 0 <= row["faithfulness"] <= 1 and row["citation_validity"] == 1.0
    assert row["er_link_f1"] == 1.0 and row["er_triple_coverage"] == 1.0
    t = row["timings"]
    assert {"retrieval_ms", "graph_traversal_ms", "llm_ms", "total_ms"} <= set(t) and t["total_ms"] > 0
    d = row["detail"]
    assert d["citations"] and d["recall"]["found"] == 1 and d["faithfulness"]["claims"] and d["nodes"][0]["node"] == "expand"
    json.dumps(row)  # fully serialisable


def test_er_kpis_only_for_the_graph_engine(runner, mini_gold) -> None:
    for engine in ("standard", "hyde"):
        row = runner.run_one(mini_gold.questions[0], engine)
        assert row["er_link_f1"] is None and row["er_triple_coverage"] is None and row["detail"]["query_er"] is None


def test_engine_failure_is_recorded_not_raised(runner, mini_gold, monkeypatch) -> None:
    monkeypatch.setitem(runner.compiled, "standard", type("Boom", (), {"invoke": lambda *a, **k: 1 / 0})())
    row = runner.run_one(mini_gold.questions[0], "standard")
    assert "ZeroDivisionError" in row["error"] and "recall" not in row


def test_no_evidence_gives_zero_recall_and_no_faithfulness(runner, mini_gold) -> None:
    runner.state_overrides = {"area_filter": ["nonexistent"]}
    row = runner.run_one(mini_gold.questions[0], "standard")
    assert row["recall"] == 0.0 and row["faithfulness"] is None  # gap disclosure has no claims
    assert "Evidence gap" in row["detail"]["answer"]


# ---------------------------------------------------------------- full run
def test_full_run_structure_and_aggregates(result) -> None:
    assert result["run_id"] == "t1" and len(result["results"]) == 9
    cfg = result["config"]
    assert cfg["engines"] == ENGINES and cfg["llm_mode"] == "offline" and cfg["qids"] == ["Q1", "Q2", "Q3"]
    assert cfg["judge"] == "lexical-proxy+sentence-split" and cfg["concurrency"] == 1
    agg = result["aggregates"]
    assert set(agg["overall"]) == set(ENGINES)
    assert set(agg["by_type"]) == {"simple_keyword", "multi_hop", "vocab_mismatch"}
    assert set(agg["by_area"]) == {"tax", "deal"}
    rows = {(r["qid"], r["engine"]): r for r in result["results"]}
    mean_recall = sum(rows[(q, "graph")]["recall"] for q in ("Q1", "Q2", "Q3")) / 3
    assert agg["overall"]["graph"]["recall"]["mean"] == pytest.approx(mean_recall)
    assert agg["by_type"]["multi_hop"]["graph"]["recall"]["mean"] == rows[("Q2", "graph")]["recall"]
    assert agg["by_area"]["tax"]["standard"]["n_questions"] == 2
    lat = agg["overall"]["graph"]["latency"]
    assert lat["n"] == 3 and lat["total"]["p50"] > 0 and {"retrieval_ms", "llm_ms"} <= set(lat["buckets"])
    assert agg["overall"]["standard"]["er_link_f1"] is None and agg["overall"]["graph"]["er_link_f1"]["n"] == 2
    build = result["graph_build_er"]
    assert build["gold_triples"] == 4 and build["correct_triples"] == 3 and build["links_total"] == 7


def test_graph_engine_recalls_the_multi_hop_chunk_standard_misses(result) -> None:
    rows = {(r["qid"], r["engine"]): r for r in result["results"]}
    assert rows[("Q2", "graph")]["recall"] >= rows[("Q2", "standard")]["recall"]


def test_warmup_runs_are_discarded(mini_deps, mini_gold) -> None:
    r = BenchmarkRunner(mini_deps, mini_gold, SentenceDecomposer(), LexicalJudge(), engines=["standard"],
                        rerank_mode="none", warmup=1, llm_mode="offline")
    out = r.run(mini_gold.questions[:2], "w")
    assert len(out["results"]) == 2 and out["config"]["warmup"] == 1
    # 1 warm-up + 2 scored synthesis calls
    assert len(mini_deps.llm.synth_calls) == 3


def test_results_are_saved_and_run_id_is_sanitised(result, tmp_path) -> None:
    path = save_results(result, tmp_path / "results")
    assert path.name == "t1.json" and json.loads(path.read_text())["run_id"] == "t1"
    assert not list((tmp_path / "results").glob("*.tmp"))
    for bad in ("../x", "a/b", "", ".hidden", "x y"):
        with pytest.raises(ValueError):
            safe_run_id(bad)


def test_report_flags_offline_runs_and_lists_tables(result) -> None:
    text = format_report(result)
    assert "OFFLINE RUN" in text and "OVERALL" in text and "BY QUESTION TYPE" in text and "BY PRACTICE AREA" in text
    assert "graph build ER" in text and "RCR%" in text and "p95" in text
    for e in ENGINES:
        assert e in text
    assert "n/a" in text  # ER kpis are not applicable to standard / hyde


# -------------------------------------------------------------- concurrency
def test_concurrency_limit_is_respected(mini_deps, mini_gold) -> None:
    for limit in (1, 2):
        r = BenchmarkRunner(mini_deps, mini_gold, SentenceDecomposer(), LexicalJudge(), engines=ENGINES,
                            rerank_mode="none", concurrency=limit, warmup=0)
        live, peak, lock = 0, 0, threading.Lock()

        def fake(q, e):
            nonlocal live, peak
            with lock:
                live += 1
                peak = max(peak, live)
            time.sleep(0.03)
            with lock:
                live -= 1
            return {"qid": q.qid, "engine": e}

        r.run_one = fake  # type: ignore[method-assign]
        rows = asyncio.run(r.run_async(mini_gold.questions, progress=None))
        assert len(rows) == 9 and peak <= limit and (limit == 1 or peak == 2)
        assert [(x["qid"], x["engine"]) for x in rows] == [(q.qid, e) for q in mini_gold.questions for e in ENGINES]


# ---------------------------------------------------------------------- CLI
@pytest.fixture
def cli_env(mini_deps, mini_gold, tmp_path, monkeypatch):
    for k in ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    cli.get_settings.cache_clear()
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(mini_gold.model_dump_json())
    monkeypatch.setattr(cli, "open_deps", lambda settings, index, llm, rerank: mini_deps)
    yield gold_path, tmp_path / "results"
    cli.get_settings.cache_clear()


def test_cli_benchmark_offline_writes_results_and_prints_table(cli_env, capsys) -> None:
    gold_path, out = cli_env
    rc = cli.main(["benchmark", "--run-id", "dry1", "--offline-llm", "--rerank", "none", "--warmup", "0",
                   "--gold", str(gold_path), "--out", str(out), "--limit", "2"])
    text = capsys.readouterr().out
    assert rc == 0 and (out / "dry1.json").exists()
    data = json.loads((out / "dry1.json").read_text())
    assert data["config"]["limit"] == 2 and data["config"]["n_questions"] == 2 and len(data["results"]) == 6
    assert "OFFLINE RUN" in text and "OVERALL" in text and str(out / "dry1.json") in text


def test_cli_requires_llm_or_offline_flag(cli_env, capsys) -> None:
    gold_path, out = cli_env
    assert cli.main(["benchmark", "--run-id", "x", "--gold", str(gold_path), "--out", str(out)]) == 2
    assert "No LLM configured" in capsys.readouterr().err and not out.exists()


def test_cli_rejects_unsafe_run_id(cli_env) -> None:
    gold_path, out = cli_env
    with pytest.raises(ValueError):
        cli.main(["benchmark", "--run-id", "../evil", "--offline-llm", "--gold", str(gold_path), "--out", str(out)])


def test_cli_uses_real_llm_judge_when_configured(cli_env, monkeypatch, mini_deps, capsys) -> None:
    from conftest import ScriptedLLM

    gold_path, out = cli_env
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_MODEL", "m")
    cli.get_settings.cache_clear()

    def verdict(m):
        s = m[0].content
        if "fact-checking judge" in s:
            return '{"verdict": "supported", "reason": "ok"}'
        if "atomic factual claims" in s:
            return '[{"claim": "Alpha Authority issues Circular Beta", "citations": ["[docA · p.1 · §Para 1]"]}]'
        return ScriptedLLM.default_handler(m)

    llm = ScriptedLLM(verdict)
    monkeypatch.setattr("app.prompts.get_chat_model", lambda settings, temperature=None: llm)
    mini_deps.llm = llm
    assert cli.main(["benchmark", "--run-id", "real1", "--rerank", "none", "--warmup", "0", "--limit", "1",
                     "--engines", "standard", "--gold", str(gold_path), "--out", str(out)]) == 0
    data = json.loads((out / "real1.json").read_text())
    assert data["config"]["llm_mode"] == "llm" and data["config"]["judge"] == "llm+llm"
    assert "OFFLINE RUN" not in capsys.readouterr().out
    assert data["results"][0]["faithfulness"] == 1.0


def test_filter_questions_combines_filters_and_keeps_gold_order(mini_gold) -> None:
    from app.evaluation.gold import filter_questions

    qs = mini_gold.questions  # Q1 tax/simple_keyword, Q2 tax/multi_hop, Q3 deal/vocab_mismatch
    ids = lambda r: [q.qid for q in r]  # noqa: E731
    assert ids(filter_questions(qs)) == ["Q1", "Q2", "Q3"] and ids(filter_questions(qs, [], [], [])) == ["Q1", "Q2", "Q3"]
    assert ids(filter_questions(qs, areas=["tax"])) == ["Q1", "Q2"]
    assert ids(filter_questions(qs, types=["multi_hop", "vocab_mismatch"])) == ["Q2", "Q3"]
    assert ids(filter_questions(qs, areas=["tax"], types=["multi_hop"])) == ["Q2"]
    assert ids(filter_questions(qs, qids=["Q3", "Q1"])) == ["Q1", "Q3"]  # gold order, not request order
    assert filter_questions(qs, areas=["deal"], qids=["Q1"]) == []
