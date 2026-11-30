"""CO-STAR system prompt, practice-area guardrails and the LLM factory.

All three engines (Standard, HyDE, Graph) call :func:`build_system_prompt`
with the same arguments shape, and the engine is deliberately *not* a
parameter, so the prompt is identical across engines for a given practice area.
"""

from __future__ import annotations

import importlib
from enum import Enum
from typing import Any

from app.config import Settings, get_settings


class PracticeArea(str, Enum):
    """Practice areas selectable in the UI."""

    TAX = "tax"
    GRC = "grc"
    DEAL = "deal"

    @classmethod
    def _missing_(cls, value: object) -> PracticeArea | None:
        """Accept common aliases (``deals``, ``deal_advisory``, ``tax_regulatory`` ...)."""
        aliases = {
            "deals": cls.DEAL,
            "deal_advisory": cls.DEAL,
            "tax_regulatory": cls.TAX,
            "risk_grc": cls.GRC,
        }
        if isinstance(value, str):
            return aliases.get(value.strip().lower())
        return None


# --- CO-STAR elements (fixed by the problem statement) ----------------------
COSTAR: dict[str, str] = {
    "Context": (
        "You are a Senior Principal Advisory AI Assistant serving PwC India consultants."
    ),
    "Objective": (
        "Provide accurate, verifiable, cited compliance analysis drawn only from the "
        "indexed corpora."
    ),
    "Style": "Professional, analytical, structured and auditable.",
    "Tone": "Authoritative, objective, risk-aware and precise.",
    "Audience": (
        "Partners, Enterprise Clients, Tax Controllers, CROs and Audit Committees."
    ),
    "Response": (
        "Structured markdown with inline statutory/clause citations and explicit gap "
        "disclosures."
    ),
}

# --- Grounding rules (zero-hallucination; shared by every practice area) ----
GROUNDING_RULES: tuple[str, ...] = (
    "Every claim must carry an inline citation to a retrieved chunk, written as the "
    "chunk id in square brackets (for example [chunk_id]) together with the document, "
    "page and section.",
    "Use only the retrieved context. Never rely on outside knowledge or guess.",
    "If the retrieved context does not support an answer or part of it, state this "
    "explicitly under an 'Evidence gaps' heading instead of filling the gap.",
)

# --- Practice-area guardrails (UI switchable) -------------------------------
GUARDRAILS: dict[PracticeArea, tuple[str, str, tuple[str, ...]]] = {
    PracticeArea.TAX: (
        "Tax & Regulatory",
        "Tax & Regulatory guardrails",
        (
            "Cite exact Section/Rule numbers for every statutory position.",
            "Distinguish prospective amendments from retrospective clarifications.",
        ),
    ),
    PracticeArea.GRC: (
        "Risk Advisory & GRC",
        "Risk Advisory & GRC guardrails",
        (
            "Flag non-compliance penalties immediately, before other analysis.",
            "Map controls to specific regulatory obligations.",
        ),
    ),
    PracticeArea.DEAL: (
        "Deal Advisory & Corporate Finance",
        "Deal Advisory & Corporate Finance guardrails",
        (
            "Highlight indemnities.",
            "Highlight MAC (Material Adverse Change) clauses.",
            "Highlight financial exposure thresholds.",
        ),
    ),
}


def guardrail_rules(practice_area: PracticeArea | str) -> tuple[str, ...]:
    """Return the guardrail rules for ``practice_area`` (enum or string value)."""
    return GUARDRAILS[PracticeArea(practice_area)][2]


def build_guardrail_block(practice_area: PracticeArea | str) -> str:
    """Render the guardrail block for one practice area as markdown."""
    area = PracticeArea(practice_area)
    name, heading, rules = GUARDRAILS[area]
    lines = [f"## {heading} ({name})", *(f"- {rule}" for rule in rules)]
    return "\n".join(lines)


def build_system_prompt(practice_area: PracticeArea | str = PracticeArea.TAX) -> str:
    """Build the shared CO-STAR system prompt with the practice-area guardrails injected.

    Args:
        practice_area: Active practice area (enum or its string value; ``"deals"``
            is accepted as an alias of ``"deal"``).

    Returns:
        The full system prompt. Identical for all engines.

    Raises:
        ValueError: If ``practice_area`` is not a known practice area.
    """
    area = PracticeArea(practice_area)
    costar = "\n".join(f"- **{key}:** {value}" for key, value in COSTAR.items())
    grounding = "\n".join(f"- {rule}" for rule in GROUNDING_RULES)
    return (
        "# System Prompt (CO-STAR)\n"
        f"{costar}\n\n"
        "## Grounding rules\n"
        f"{grounding}\n\n"
        f"{build_guardrail_block(area)}\n"
    )


# --- LLM factory -------------------------------------------------------------
class LLMConfigError(RuntimeError):
    """Raised when the LLM provider is misconfigured (missing key/model/package)."""


def _load_provider_class(module: str, cls: str, package_hint: str) -> Any:
    """Import ``cls`` from ``module`` lazily, with an actionable error message."""
    try:
        return getattr(importlib.import_module(module), cls)
    except ImportError as exc:
        raise LLMConfigError(f"Missing dependency: pip install {package_hint}") from exc


def get_chat_model(
    settings: Settings | None = None,
    *,
    provider: str | None = None,
    temperature: float | None = None,
) -> Any:
    """Create a LangChain chat model for the configured provider.

    Args:
        settings: Settings to use (defaults to :func:`app.config.get_settings`).
        provider: Override ``LLM_PROVIDER`` (``"anthropic"`` or ``"openai"``).
        temperature: Sampling temperature; omitted (provider default) when ``None``.

    Raises:
        LLMConfigError: Unknown provider, or missing API key / model / package.
    """
    cfg = settings or get_settings()
    name = (provider or cfg.llm_provider).lower()

    if name == "anthropic":
        key, model = cfg.anthropic_api_key, cfg.anthropic_model
        env_key, env_model = "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"
        cls = lambda: _load_provider_class(  # noqa: E731
            "langchain_anthropic", "ChatAnthropic", "langchain-anthropic"
        )
    elif name == "openai":
        key, model = cfg.openai_api_key, cfg.openai_model
        env_key, env_model = "OPENAI_API_KEY", "OPENAI_MODEL"
        cls = lambda: _load_provider_class(  # noqa: E731
            "langchain_openai", "ChatOpenAI", "langchain-openai"
        )
    else:
        raise LLMConfigError(f"Unsupported LLM_PROVIDER {name!r}; use 'anthropic' or 'openai'")

    if key is None:
        raise LLMConfigError(f"{env_key} is not set (add it to .env)")
    if not model:
        raise LLMConfigError(f"{env_model} is not set (add it to .env)")

    kwargs: dict[str, Any] = {"model": model, "api_key": key.get_secret_value(),
                              "timeout": cfg.llm_timeout_s, "max_retries": cfg.llm_max_retries}
    if name == "openai" and cfg.openai_base_url:
        kwargs["base_url"] = cfg.openai_base_url
    if temperature is not None:
        kwargs["temperature"] = temperature
    return cls()(**kwargs)
