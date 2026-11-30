"""Tests for app.prompts: CO-STAR, guardrails and the LLM factory."""

import sys
import types
from typing import Any

import pytest

from app.config import Settings
from app.prompts import (
    COSTAR,
    GROUNDING_RULES,
    GUARDRAILS,
    LLMConfigError,
    PracticeArea,
    build_system_prompt,
    get_chat_model,
)

# Phrases required verbatim by the spec, per element (case-insensitive match).
COSTAR_REQUIRED = {
    "Context": ["Senior Principal Advisory AI Assistant", "PwC India consultants"],
    "Objective": ["accurate", "verifiable", "cited compliance analysis", "indexed corpora"],
    "Style": ["professional", "analytical", "structured", "auditable"],
    "Tone": ["authoritative", "objective", "risk-aware", "precise"],
    "Audience": ["Partners", "Enterprise Clients", "Tax Controllers", "CROs", "Audit Committees"],
    "Response": ["structured markdown", "inline statutory/clause citations", "gap disclosures"],
}

GUARDRAIL_REQUIRED = {
    PracticeArea.TAX: ["exact Section/Rule numbers", "prospective amendments", "retrospective clarifications"],
    PracticeArea.GRC: ["non-compliance penalties immediately", "controls", "regulatory obligations"],
    PracticeArea.DEAL: ["indemnities", "MAC", "financial exposure thresholds"],
}


@pytest.mark.parametrize("area", list(PracticeArea))
@pytest.mark.parametrize("element", list(COSTAR_REQUIRED))
def test_each_costar_element_in_prompt(area: PracticeArea, element: str) -> None:
    prompt = build_system_prompt(area)
    assert f"**{element}:**" in prompt
    for phrase in COSTAR_REQUIRED[element]:
        assert phrase.lower() in prompt.lower(), f"{element}: {phrase!r} missing"


def test_costar_has_exactly_the_six_elements() -> None:
    assert list(COSTAR) == ["Context", "Objective", "Style", "Tone", "Audience", "Response"]


@pytest.mark.parametrize("area", list(PracticeArea))
def test_every_guardrail_rule_in_its_prompt(area: PracticeArea) -> None:
    prompt = build_system_prompt(area)
    for rule in GUARDRAILS[area][2]:
        assert f"- {rule}" in prompt
    for phrase in GUARDRAIL_REQUIRED[area]:
        assert phrase.lower() in prompt.lower()


@pytest.mark.parametrize("area", list(PracticeArea))
def test_other_areas_guardrails_not_injected(area: PracticeArea) -> None:
    prompt = build_system_prompt(area)
    for other in PracticeArea:
        if other is area:
            continue
        for rule in GUARDRAILS[other][2]:
            assert rule not in prompt


@pytest.mark.parametrize("area", list(PracticeArea))
def test_grounding_rules_always_present(area: PracticeArea) -> None:
    prompt = build_system_prompt(area)
    for rule in GROUNDING_RULES:
        assert rule in prompt
    assert "Evidence gaps" in prompt


def test_prompt_is_deterministic_and_engine_independent() -> None:
    # Engines share one builder with no engine parameter, so output is identical.
    assert build_system_prompt("tax") == build_system_prompt(PracticeArea.TAX)
    assert build_system_prompt("tax") != build_system_prompt("grc")


def test_deals_alias_and_unknown_area() -> None:
    assert build_system_prompt("deals") == build_system_prompt("deal")
    with pytest.raises(ValueError):
        build_system_prompt("legal")


# --- LLM factory -------------------------------------------------------------
class FakeChat:
    """Stand-in for a LangChain chat model that records constructor kwargs."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


@pytest.fixture
def fake_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    for module, cls in [("langchain_anthropic", "ChatAnthropic"), ("langchain_openai", "ChatOpenAI")]:
        mod = types.ModuleType(module)
        setattr(mod, cls, type(cls, (FakeChat,), {}))
        monkeypatch.setitem(sys.modules, module, mod)


def settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)


def test_factory_anthropic(fake_providers: None) -> None:
    llm = get_chat_model(
        settings(llm_provider="anthropic", anthropic_api_key="k1", anthropic_model="m1"),
        temperature=0.0,
    )
    assert type(llm).__name__ == "ChatAnthropic"
    assert llm.kwargs == {"model": "m1", "api_key": "k1", "temperature": 0.0, "timeout": 60.0, "max_retries": 2}


def test_factory_openai_via_override(fake_providers: None) -> None:
    llm = get_chat_model(
        settings(llm_provider="anthropic", openai_api_key="k2", openai_model="m2"),
        provider="openai",
    )
    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.kwargs == {"model": "m2", "api_key": "k2", "timeout": 60.0, "max_retries": 2}  # temperature omitted when None


def test_factory_openai_compatible_base_url(fake_providers: None) -> None:
    """OpenRouter & co: OPENAI_BASE_URL is forwarded to the client, and only for the openai provider."""
    url = "https://openrouter.ai/api/v1"
    llm = get_chat_model(settings(llm_provider="openai", openai_api_key="k", openai_model="anthropic/claude-sonnet-5.5", openai_base_url=url))
    assert llm.kwargs == {"model": "anthropic/claude-sonnet-5.5", "api_key": "k", "base_url": url, "timeout": 60.0, "max_retries": 2}
    other = get_chat_model(settings(llm_provider="anthropic", anthropic_api_key="a", anthropic_model="m", openai_base_url=url))
    assert "base_url" not in other.kwargs


def test_factory_missing_key_or_model(fake_providers: None) -> None:
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        get_chat_model(settings(anthropic_model="m"))
    with pytest.raises(LLMConfigError, match="OPENAI_MODEL"):
        get_chat_model(settings(llm_provider="openai", openai_api_key="k"))


def test_factory_unknown_provider() -> None:
    with pytest.raises(LLMConfigError, match="Unsupported"):
        get_chat_model(settings(), provider="gemini")


def test_factory_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)  # forces ImportError
    with pytest.raises(LLMConfigError, match="langchain-anthropic"):
        get_chat_model(settings(anthropic_api_key="k", anthropic_model="m"))


def test_llm_timeout_and_retries_are_configurable_and_bounded(fake_providers: None) -> None:
    llm = get_chat_model(settings(llm_provider="anthropic", anthropic_api_key="k", anthropic_model="m",
                                  llm_timeout_s=5, llm_max_retries=0))
    assert llm.kwargs["timeout"] == 5 and llm.kwargs["max_retries"] == 0
    with pytest.raises(ValueError):
        settings(llm_timeout_s=0)
    with pytest.raises(ValueError):
        settings(llm_max_retries=99)
