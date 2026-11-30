"""KPI 1 - Retrieval Context Recall: fraction of gold facts found in the retrieved chunks.

A gold fact ``(doc, section, evidence_quote)`` is *found* when some retrieved chunk of the same
document either contains the quote verbatim (whitespace/case-normalised) or covers >= ``threshold``
of its tokens (fuzzy containment, tolerant to chunk-boundary cuts and OCR noise); a chunk that
starts in the fact's section and covers >= 0.5 of the quote also counts (quote cut by a chunk edge).
Recall is computed on the context actually sent to the LLM (``at='context'``) and, separately, on
every retrieved candidate (``at='candidates'``).
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from app.evaluation.gold import GoldFact

_TOK = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def tokens(text: str) -> set[str]:
    return set(_TOK.findall(text.casefold()))


def containment(quote: str, chunk_text: str) -> float:
    """Fraction of the quote's tokens present in the chunk (1.0 for a verbatim substring)."""
    if norm(quote) in norm(chunk_text):
        return 1.0
    q = tokens(quote)
    return len(q & tokens(chunk_text)) / len(q) if q else 0.0


class FactMatch(BaseModel):
    """Result for one gold fact."""

    doc: str
    section: str
    found: bool
    match: str | None = Field(None, description="exact | fuzzy | section")
    chunk_id: str | None = None
    score: float = 0.0


class RecallResult(BaseModel):
    """Recall over a set of gold facts."""

    value: float | None
    found: int
    total: int
    facts: list[FactMatch]


def match_fact(fact: GoldFact, chunks: Sequence[Document], threshold: float = 0.9) -> FactMatch:
    """Best matching chunk for one gold fact (same doc id required)."""
    best = FactMatch(doc=fact.doc, section=fact.section, found=False)
    for c in chunks:
        m = c.metadata
        if m.get("doc_id") != fact.doc:
            continue
        score = containment(fact.evidence_quote, c.page_content)
        kind = "exact" if score == 1.0 else "fuzzy" if score >= threshold else None
        if kind is None and score >= 0.5 and fact.section in [m.get("section"), *(m.get("sections") or [])]:
            kind = "section"
        if kind and (not best.found or score > best.score):
            best = FactMatch(doc=fact.doc, section=fact.section, found=True, match=kind,
                             chunk_id=m.get("chunk_id"), score=round(score, 3))
    return best


def retrieval_context_recall(facts: Sequence[GoldFact], chunks: Sequence[Document],
                             threshold: float = 0.9) -> RecallResult:
    """Fraction of ``facts`` found in ``chunks`` (``value=None`` when there are no gold facts)."""
    matches = [match_fact(f, chunks, threshold) for f in facts]
    found = sum(m.found for m in matches)
    return RecallResult(value=(found / len(matches)) if matches else None, found=found, total=len(matches),
                        facts=matches)


def candidate_chunk_ids(state: Mapping[str, Any]) -> list[str]:
    """Every chunk id any retrieval list returned (ordered, deduplicated)."""
    ids: list[str] = []
    for key in ("reranked", "fused", "vector_hits", "bm25_hits", "graph_hits"):
        ids += [h.chunk_id for h in state.get(key) or []]
    return list(dict.fromkeys(ids))


def context_chunk_ids(state: Mapping[str, Any]) -> list[str]:
    """Chunks the LLM saw; falls back to the reranked/fused list if synthesis did not run."""
    if state.get("context_chunk_ids"):
        return list(state["context_chunk_ids"])
    for key in ("reranked", "fused", "vector_hits"):
        if state.get(key):
            return [h.chunk_id for h in state[key]]
    return []
