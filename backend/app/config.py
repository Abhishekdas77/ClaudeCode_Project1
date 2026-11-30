"""Application settings and RAG hyperparameters.

Settings are read from environment variables / the project-root ``.env`` file
(never committed; see ``.env.example``). Hyperparameters have spec defaults,
can be changed through the environment, and can be overridden per request via
:meth:`Hyperparams.with_overrides` / :func:`resolve_hyperparams`.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LLMProvider = Literal["anthropic", "openai"]


class Hyperparams(BaseModel):
    """Tunable RAG hyperparameters (spec defaults; validated on every change)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    chunk_size: int = Field(600, ge=50, le=4096, description="Chunk size in tokens")
    chunk_overlap: int = Field(60, ge=0, description="Overlap between chunks in tokens")
    hyde_n: int = Field(3, ge=1, le=10, description="Hypothetical documents for HyDE")
    graph_hops_k: int = Field(2, ge=1, le=6, description="Graph traversal depth")
    rrf_alpha: int = Field(60, ge=1, le=1000, description="RRF constant (k in 1/(k+rank))")

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Hyperparams:
        """Reject an overlap that is not strictly smaller than the chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    def with_overrides(self, overrides: Mapping[str, Any] | None = None, **kwargs: Any) -> Hyperparams:
        """Return a new, re-validated instance with the given fields replaced.

        ``None`` values are ignored so partial API payloads can be passed through.
        Unknown field names raise ``ValidationError``.
        """
        merged: dict[str, Any] = {**(overrides or {}), **kwargs}
        updates = {k: v for k, v in merged.items() if v is not None}
        return type(self).model_validate({**self.model_dump(), **updates})


class Settings(BaseSettings):
    """Environment-backed settings. Secrets are held as ``SecretStr``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # LLM
    llm_provider: LLMProvider = "anthropic"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    # Optional: any OpenAI-compatible endpoint (e.g. OpenRouter: https://openrouter.ai/api/v1). Unset = OpenAI itself.
    openai_base_url: str | None = None
    # Hard limits on every LLM call so a hung provider cannot hang a request (seconds / retry count).
    llm_timeout_s: float = Field(60.0, gt=0, le=600)
    llm_max_retries: int = Field(2, ge=0, le=6)

    # Embeddings / storage
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    chroma_persist_dir: Path = PROJECT_ROOT / "data" / "processed" / "chroma"
    graph_backend: Literal["networkx", "neo4j"] = "networkx"

    # Hyperparameter defaults (CHUNK_SIZE, CHUNK_OVERLAP, HYDE_N, GRAPH_HOPS_K, RRF_ALPHA)
    chunk_size: int = 600
    chunk_overlap: int = 60
    hyde_n: int = 3
    graph_hops_k: int = 2
    rrf_alpha: int = 60

    @property
    def hyperparams(self) -> Hyperparams:
        """Default hyperparameters derived from the environment (validated)."""
        return Hyperparams(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            hyde_n=self.hyde_n,
            graph_hops_k=self.graph_hops_k,
            rrf_alpha=self.rrf_alpha,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached :class:`Settings` (call ``cache_clear()`` in tests)."""
    return Settings()


def resolve_hyperparams(
    overrides: Mapping[str, Any] | None = None, settings: Settings | None = None
) -> Hyperparams:
    """Return environment defaults with per-request ``overrides`` applied."""
    base = (settings or get_settings()).hyperparams
    return base.with_overrides(overrides)
