"""KPI 2 - Faithfulness (0.0-1.0) and citation validity.

1. *Claim decomposition*: an LLM splits the answer into atomic claims, keeping the citation tags next to
   each claim (falls back to sentence splitting if the LLM output cannot be parsed). Evidence-gap text
   and the "Unverified" banner are not claims.
2. *Entailment judge*: for each claim, an LLM judge sees ONLY the text of the chunks that claim cites and
   answers supported / partial / unsupported. A claim with no valid citation is *uncited* (score 0).
3. ``faithfulness = sum(score) / n_claims`` with supported = 1, partial = 0.5, otherwise 0 (strict variant:
   supported only). Judge parse failures count as unsupported (conservative) and are reported.
4. ``citation_validity = valid citations / (valid + stripped-as-invalid)`` taken from the synthesis step.

``LexicalJudge`` / ``SentenceDecomposer`` are cheap deterministic proxies for offline runs; results
produced with them are not LLM-judged and must be labelled as such.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Mapping, Protocol, Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

TAG_RE = re.compile(r"\[[^\[\]\n]+ · [^\[\]\n]+\]")
SCORES = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "uncited": 0.0}
MAX_CLAIMS = 15


class Claim(BaseModel):
    """An atomic claim and the citation tags attached to it."""

    text: str
    tags: list[str] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    """Judge result for one claim."""

    claim: str
    tags: list[str]
    chunk_ids: list[str]
    verdict: str  # supported | partial | unsupported | uncited
    reason: str = ""
    judge_error: bool = False


class FaithfulnessResult(BaseModel):
    """Faithfulness of one answer."""

    value: float | None  # None when the answer has no claims (e.g. a gap disclosure)
    strict: float | None
    n_claims: int
    supported: int
    partial: int
    unsupported: int
    uncited: int
    judge_errors: int = 0
    citation_validity: float | None = None
    valid_citations: int = 0
    invalid_citations: int = 0
    claims: list[ClaimVerdict] = Field(default_factory=list)
    judge: str = ""


# ----------------------------------------------------------- claim extraction
def _text(resp: Any) -> str:
    c = getattr(resp, "content", resp)
    if isinstance(c, str):
        return c
    return " ".join(b.get("text", "") for b in c if isinstance(b, dict)) if isinstance(c, list) else str(c)


def strip_non_claims(answer: str) -> str:
    """Remove the Unverified banner, the 'Evidence gaps' section, headings and empty lines."""
    body = re.split(r"(?im)^[#*\s]*evidence gaps?[*:\s]*$", answer)[0]
    lines = [ln for ln in body.splitlines()
             if ln.strip() and not ln.lstrip().startswith(("#", "> **Unverified", "**Offline", "**Evidence gap"))]
    return "\n".join(lines)


class Decomposer(Protocol):
    name: str

    def decompose(self, answer: str) -> list[Claim]: ...


class SentenceDecomposer:
    """Deterministic fallback: one claim per bullet/sentence (tags stay attached to their sentence)."""

    name = "sentence-split"

    def decompose(self, answer: str) -> list[Claim]:
        claims: list[Claim] = []
        for line in strip_non_claims(answer).splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z*])", line):  # a tag after the period stays with its sentence
                tags = TAG_RE.findall(sent)
                text = re.sub(r"\s+", " ", TAG_RE.sub("", sent)).strip(" *_")
                if len(text.split()) >= 3:
                    claims.append(Claim(text=text, tags=tags))
        return claims[:MAX_CLAIMS]


DECOMPOSE_SYSTEM = (
    "You split an answer into atomic factual claims for fact-checking. Each claim must be a single, "
    "self-contained statement (resolve pronouns). Keep, for each claim, the citation tags (text in square "
    "brackets such as [Doc · p.1 · §Clause 9.2]) that appear next to it in the answer. Ignore statements "
    "about missing evidence, headings and meta commentary. Reply with ONLY a JSON list: "
    '[{"claim": "...", "citations": ["[Doc · p.1 · §X]"]}]'
)


class LLMDecomposer:
    """LLM claim decomposition with sentence-split fallback on parse failure."""

    def __init__(self, llm: Any) -> None:
        self.llm, self.name, self.fallbacks = llm, "llm", 0

    def decompose(self, answer: str) -> list[Claim]:
        body = strip_non_claims(answer)
        if not body.strip():
            return []
        try:
            raw = _text(self.llm.invoke([SystemMessage(content=DECOMPOSE_SYSTEM), HumanMessage(content=body)]))
            data = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))  # type: ignore[union-attr]
            claims = [Claim(text=str(d["claim"]).strip(), tags=[str(t) for t in d.get("citations", [])])
                      for d in data if str(d.get("claim", "")).strip()]
            return claims[:MAX_CLAIMS]
        except Exception as exc:
            log.warning("claim decomposition failed (%s); using sentence split", exc)
            self.fallbacks += 1
            return SentenceDecomposer().decompose(answer)


# --------------------------------------------------------------------- judges
class Judge(Protocol):
    name: str

    def judge(self, claim: str, evidence: str) -> tuple[str, str]:
        """Return ``(verdict, reason)``; verdict in supported | partial | unsupported."""
        ...


JUDGE_SYSTEM = (
    "You are a strict fact-checking judge. Decide whether the CLAIM is entailed by the EVIDENCE alone. "
    "Do not use outside knowledge. 'supported' = every part of the claim (numbers, dates, section numbers, "
    "conditions) is stated in the evidence; 'partial' = some parts are supported and some are not stated; "
    "'unsupported' = not stated or contradicted. Reply with ONLY JSON: "
    '{"verdict": "supported|partial|unsupported", "reason": "<one sentence>"}'
)


class JudgeError(RuntimeError):
    """The judge output could not be parsed."""


class LLMJudge:
    """LLM entailment judge (temperature 0 recommended); sees only the cited chunk text."""

    def __init__(self, llm: Any, retries: int = 1) -> None:
        self.llm, self.retries, self.name = llm, retries, "llm"

    def judge(self, claim: str, evidence: str) -> tuple[str, str]:
        last = ""
        for _ in range(self.retries + 1):
            raw = _text(self.llm.invoke([SystemMessage(content=JUDGE_SYSTEM),
                                         HumanMessage(content=f"EVIDENCE:\n{evidence}\n\nCLAIM: {claim}")]))
            try:
                data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))  # type: ignore[union-attr]
                verdict = str(data["verdict"]).strip().lower()
                if verdict in ("supported", "partial", "unsupported"):
                    return verdict, str(data.get("reason", ""))
            except Exception:
                pass
            last = raw[:120]
        raise JudgeError(f"unparseable judge output: {last!r}")


_STOP = {"the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "be", "by", "for", "on", "at", "as", "that",
         "it", "this", "with", "from", "under", "shall", "any"}


class LexicalJudge:
    """OFFLINE PROXY (not an entailment judge): share of the claim's content words found in the evidence."""

    name = "lexical-proxy"

    def __init__(self, supported: float = 0.8, partial: float = 0.5) -> None:
        self.supported, self.partial = supported, partial

    def judge(self, claim: str, evidence: str) -> tuple[str, str]:
        words = {w for w in re.findall(r"[a-z0-9][a-z0-9.%/\-]*", claim.casefold()) if w not in _STOP}
        have = set(re.findall(r"[a-z0-9][a-z0-9.%/\-]*", evidence.casefold()))
        share = len(words & have) / len(words) if words else 0.0
        verdict = "supported" if share >= self.supported else "partial" if share >= self.partial else "unsupported"
        return verdict, f"lexical overlap {share:.2f}"


# --------------------------------------------------------------- evaluation
def evaluate_faithfulness(
    answer: str,
    citation_tags: Mapping[str, str],
    chunk_text: Mapping[str, str],
    decomposer: Decomposer,
    judge: Judge,
    warnings: Sequence[str] = (),
) -> FaithfulnessResult:
    """Score one answer.

    Args:
        answer: Final (validated) answer text.
        citation_tags: ``{tag: chunk_id}`` for the citations that survived validation.
        chunk_text: ``{chunk_id: text}`` of the retrieved chunks.
        warnings: ``state.citation_warnings`` (stripped citations count as invalid).
    """
    valid = sum(len(re.findall(re.escape(t), answer)) for t in citation_tags)
    invalid = sum(1 for w in warnings if w.startswith("removed citation"))
    validity = valid / (valid + invalid) if (valid + invalid) else None
    claims = decomposer.decompose(answer)
    verdicts: list[ClaimVerdict] = []
    for c in claims:
        ids = list(dict.fromkeys(citation_tags[t] for t in c.tags if t in citation_tags and citation_tags[t] in chunk_text))
        if not ids:
            verdicts.append(ClaimVerdict(claim=c.text, tags=c.tags, chunk_ids=[], verdict="uncited",
                                         reason="no valid citation attached to this claim"))
            continue
        evidence = "\n\n".join(chunk_text[i] for i in ids)  # ONLY the cited chunks
        try:
            verdict, reason = judge.judge(c.text, evidence)
            err = False
        except Exception as exc:
            verdict, reason, err = "unsupported", f"judge error: {exc}", True
        verdicts.append(ClaimVerdict(claim=c.text, tags=c.tags, chunk_ids=ids, verdict=verdict, reason=reason,
                                     judge_error=err))
    n = len(verdicts)
    count = lambda v: sum(x.verdict == v for x in verdicts)  # noqa: E731
    return FaithfulnessResult(
        value=(sum(SCORES[x.verdict] for x in verdicts) / n) if n else None,
        strict=(count("supported") / n) if n else None,
        n_claims=n, supported=count("supported"), partial=count("partial"), unsupported=count("unsupported"),
        uncited=count("uncited"), judge_errors=sum(x.judge_error for x in verdicts), citation_validity=validity,
        valid_citations=valid, invalid_citations=invalid, claims=verdicts,
        judge=f"{judge.name}+{decomposer.name}")
