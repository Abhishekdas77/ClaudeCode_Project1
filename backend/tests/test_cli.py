"""Tests for app.cli (the ingest command)."""

import json

import pytest

from app import cli
from app.config import Settings
from app.pipeline.embeddings import BgeEmbedder
from app.pipeline.heuristic_extraction import HeuristicExtractor
from app.prompts import LLMConfigError
from conftest import BowEncoder

KEYS = ["LLM_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL"]


@pytest.fixture(autouse=True)
def clean_env_and_fake_embedder(monkeypatch, bge_tok):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    cli.get_settings.cache_clear()

    def fake_embedder(model_name, tokenizer=None, cache_dir=None, batch_size=32):
        return BgeEmbedder(model_name, model=BowEncoder(), tokenizer=bge_tok, cache_dir=cache_dir, batch_size=batch_size)

    monkeypatch.setattr(cli, "BgeEmbedder", fake_embedder)  # avoid loading the 1.3 GB model in unit tests
    yield
    cli.get_settings.cache_clear()


def test_ingest_prints_required_stats(raw_dir, tmp_path, capsys) -> None:
    rc = cli.main(["ingest", str(raw_dir), "--out", str(tmp_path / "out"), "--no-node2vec"])
    out = capsys.readouterr().out
    assert rc == 0
    for label in ("documents", "chunks", "avg tokens / chunk", "entities", "relations", "extractor"):
        assert label in out
    assert "heuristic-v1" in out and "files ingested        : 12" in out


def test_json_output_and_node2vec(raw_dir, tmp_path, capsys) -> None:
    assert cli.main(["ingest", str(raw_dir), "--out", str(tmp_path / "o"), "--json", "--node2vec-dim", "8"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["documents"] == 12 and data["chunks"] == 22 and data["node2vec_backend"] in ("svd", "node2vec")
    assert data["avg_tokens_per_chunk"] > 0 and data["entities"] > 0 and data["relations"] > 0
    assert (tmp_path / "o" / "graph.json").exists() and (tmp_path / "o" / "node2vec.npz").exists()


def test_practice_area_flag_filters_directory(raw_dir, tmp_path, capsys) -> None:
    assert cli.main(["ingest", str(raw_dir), "--practice-area", "tax", "--out", str(tmp_path / "o"),
                     "--json", "--no-node2vec"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["files"] == 4 and data["documents"] == 4 and len(data["skipped_files"]) == 8


def test_chunk_size_override_changes_chunking(raw_dir, tmp_path, capsys) -> None:
    cli.main(["ingest", str(raw_dir / "SAMPLE_deal_mock_spa.pdf"), "--out", str(tmp_path / "a"), "--json", "--no-node2vec"])
    default = json.loads(capsys.readouterr().out)["chunks"]
    cli.main(["ingest", str(raw_dir / "SAMPLE_deal_mock_spa.pdf"), "--out", str(tmp_path / "b"), "--json",
              "--no-node2vec", "--chunk-size", "100", "--chunk-overlap", "10"])
    assert json.loads(capsys.readouterr().out)["chunks"] > default


def test_empty_input_returns_nonzero(tmp_path, capsys) -> None:
    (tmp_path / "empty").mkdir()
    assert cli.main(["ingest", str(tmp_path / "empty"), "--out", str(tmp_path / "o"), "--no-node2vec"]) == 1


def test_extractor_selection(tmp_path) -> None:
    s = Settings(_env_file=None)
    assert not cli.llm_configured(s)
    assert isinstance(cli.build_extractor("auto", s, tmp_path), HeuristicExtractor)
    assert isinstance(cli.build_extractor("heuristic", s, tmp_path), HeuristicExtractor)
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        cli.build_extractor("llm", s, tmp_path)
    configured = Settings(_env_file=None, anthropic_api_key="k", anthropic_model="m")
    assert cli.llm_configured(configured)
    assert not cli.llm_configured(Settings(_env_file=None, llm_provider="openai", openai_api_key="k"))


def test_llm_extractor_is_built_when_configured(tmp_path, monkeypatch) -> None:
    class FakeLLM:
        def with_structured_output(self, schema):
            return self

    monkeypatch.setattr("app.prompts.get_chat_model", lambda settings, temperature=None: FakeLLM())
    s = Settings(_env_file=None, anthropic_api_key="k", anthropic_model="m1")
    ex = cli.build_extractor("auto", s, tmp_path / "cache")
    assert ex.__class__.__name__ == "EntityRelationExtractor" and ex.model_name == "anthropic:m1"
    assert (tmp_path / "cache").is_dir()


def test_parser_rejects_bad_practice_area() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ingest", "x", "--practice-area", "legal"])
