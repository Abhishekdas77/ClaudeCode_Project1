"""Tests for app.config."""

import pytest
from pydantic import ValidationError

from app.config import Hyperparams, Settings, resolve_hyperparams

ENV_KEYS = [
    "LLM_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL",
    "CHUNK_SIZE", "CHUNK_OVERLAP", "HYDE_N", "GRAPH_HOPS_K", "RRF_ALPHA",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove ambient config so tests see only defaults."""
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def make_settings() -> Settings:
    """Build Settings without reading the real .env file."""
    return Settings(_env_file=None)


def test_spec_defaults() -> None:
    hp = make_settings().hyperparams
    assert (hp.chunk_size, hp.chunk_overlap, hp.hyde_n, hp.graph_hops_k, hp.rrf_alpha) == (
        600, 60, 3, 2, 60,
    )


def test_env_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "400")
    monkeypatch.setenv("CHUNK_OVERLAP", "40")
    monkeypatch.setenv("HYDE_N", "5")
    hp = make_settings().hyperparams
    assert (hp.chunk_size, hp.chunk_overlap, hp.hyde_n) == (400, 40, 5)


def test_empty_env_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "")
    monkeypatch.setenv("ANTHROPIC_MODEL", "")
    s = make_settings()
    assert s.chunk_size == 600 and s.anthropic_model is None


def test_runtime_overrides_do_not_mutate_defaults() -> None:
    base = make_settings().hyperparams
    changed = base.with_overrides({"graph_hops_k": 3, "rrf_alpha": None}, hyde_n=4)
    assert (changed.graph_hops_k, changed.hyde_n, changed.rrf_alpha) == (3, 4, 60)
    assert base.graph_hops_k == 2 and base.hyde_n == 3


def test_resolve_hyperparams_applies_overrides() -> None:
    hp = resolve_hyperparams({"chunk_size": 800}, settings=make_settings())
    assert hp.chunk_size == 800 and hp.chunk_overlap == 60


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValidationError):
        Hyperparams(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValidationError):
        Hyperparams().with_overrides(chunk_overlap=600)


def test_unknown_override_rejected() -> None:
    with pytest.raises(ValidationError):
        Hyperparams().with_overrides({"top_p": 1})


@pytest.mark.parametrize("field", ["hyde_n", "graph_hops_k", "rrf_alpha"])
def test_non_positive_values_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        Hyperparams().with_overrides({field: 0})


def test_secrets_are_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    s = make_settings()
    assert "sk-secret" not in repr(s)
    assert s.anthropic_api_key is not None and s.anthropic_api_key.get_secret_value() == "sk-secret"
