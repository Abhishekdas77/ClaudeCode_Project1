"""Shared synthesis node: grounded answer with validated inline citations.

Citations use the tag ``[Doc · p.X · §Y]`` shown above each source in the prompt; the tag is
mapped back to a chunk id. After generation every bracketed citation is checked against the
retrieved set: unknown ones are stripped and reported in ``citation_warnings``. With no
evidence the LLM is not called and an explicit gap disclosure is returned instead.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from app.engines.runtime import Ctx, EngineDeps
from app.engines.state import Citation, Hit, RAGState
from app.prompts import build_system_prompt

log = logging.getLogger(__name__)
LLM_FAILED_ANSWER = (
    "> **No answer generated:** the language model could not be reached (timeout, rate limit or provider error). "
    "Nothing below has been synthesised; review the retrieved sources directly or retry."
)
NO_EVIDENCE_ANSWER = (
    "**Evidence gap:** no relevant passages were retrieved from the indexed corpora for this question, "
    "so no answer can be given. Please add or ingest the relevant documents, or rephrase the question."
)
SYNTH_INSTRUCTIONS = (
    "Answer the question using ONLY the sources below. Cite every claim inline with the EXACT citation tag "
    "printed above the source (including the square brackets), e.g. [Doc · p.1 · §Clause 9.2]; use one "
    "bracket per source. Do not invent tags. If the sources do not fully answer the question, say what is "
    "missing under an 'Evidence gaps' heading instead of guessing. Use structured markdown."
)
_BRACKET = re.compile(r"\[([^\[\]\n]{3,300})\]")
_CHUNK_ID = re.compile(r"#p\d+-\d+-[0-9a-f]{8}")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def citation_tag(meta: dict[str, Any]) -> str:
    """``[Doc · p.X · §Y]`` for a chunk (``n/a`` when the page or section is unknown)."""
    sec = meta.get("section") or next(iter(meta.get("sections") or []), None) or "n/a"
    page = meta.get("page")
    return f"[{meta.get('doc_id', 'doc')} · p.{page if page is not None else 'n/a'} · §{sec}]"


def build_context(chunks: Sequence[Document]) -> tuple[str, dict[str, str]]:
    """Return the prompt's source block and ``{tag: chunk_id}`` (duplicate tags get ``#n``)."""
    tags: dict[str, str] = {}
    blocks: list[str] = []
    for c in chunks:
        tag = citation_tag(c.metadata)
        base, n = tag, 1
        while tag in tags:
            n += 1
            tag = base[:-1] + f" #{n}]"
        tags[tag] = c.metadata["chunk_id"]
        blocks.append(f"{tag}\n{c.page_content}")
    return "\n\n".join(blocks), tags


def validate_citations(answer: str, tags: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """Check every citation-looking ``[...]`` against the retrieved set.

    Returns ``(clean_answer, used_chunk_ids_in_order, warnings)``. Valid citations are rewritten to
    their canonical tag; invalid ones (not in ``tags``) are removed and reported.
    """
    lookup = {_norm(t): (t, c) for t, c in tags.items()}
    ids = {c: t for t, c in tags.items()}
    used: list[str] = []
    warnings: list[str] = []

    def citation_like(s: str) -> bool:
        return "·" in s or "§" in s or bool(_CHUNK_ID.search(s))

    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        if not citation_like(inner):
            return m.group(0)  # ordinary bracketed text / markdown, not a citation
        parts = [p.strip() for p in inner.split(";")] if "·" in inner else [inner.strip()]
        kept: list[str] = []
        for part in parts:
            key = _norm(part if part.startswith("[") else f"[{part}]") if "·" in part else None
            hit = lookup.get(key) if key else None
            if hit is None and part in ids:  # raw chunk id
                hit = (ids[part], part)
            if hit is None:
                warnings.append(f"removed citation not in retrieved set: [{part}]")
                continue
            tag, chunk_id = hit
            if chunk_id not in used:
                used.append(chunk_id)
            kept.append(tag)
        return " ".join(kept)

    clean = _BRACKET.sub(repl, answer)
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r" +([.,;:])", r"\1", clean)
    return clean, used, warnings


def extract_gaps(answer: str) -> list[str]:
    """Bullet lines under an 'Evidence gaps' heading (any markdown heading level or bold)."""
    m = re.search(r"(?im)^[#*\s]*evidence gaps?[*:\s]*\n(.*?)(?=\n#|\Z)", answer, re.S)
    if not m:
        return []
    return [re.sub(r"^[-*\d.\s]+", "", ln).strip() for ln in m.group(1).splitlines() if ln.strip()]


def _text(resp: Any) -> str:
    c = getattr(resp, "content", resp)
    if isinstance(c, str):
        return c
    return " ".join(b.get("text", "") for b in c if isinstance(b, dict)) if isinstance(c, list) else str(c)


def context_hits(state: RAGState) -> list[Hit]:
    """The list synthesis uses: reranked, else fused, else the raw retrieval lists (first non-empty)."""
    for key in ("reranked", "fused", "vector_hits", "graph_hits", "bm25_hits"):
        if state.get(key):
            return list(state[key])[: state.get("rerank_top_n", 5)]  # type: ignore[literal-required]
    return []


def make_synthesize(deps: EngineDeps):
    """The one synthesis node used by every engine (same prompt, same LLM)."""

    def synthesize(state: RAGState, ctx: Ctx) -> dict[str, Any]:
        chunks = [d for d in (deps.chunks.get(h.chunk_id) for h in context_hits(state)) if d is not None]
        if not chunks:
            return {"answer": NO_EVIDENCE_ANSWER, "citations": [], "context_chunk_ids": [],
                    "gaps": ["No supporting evidence retrieved for this question."], "citation_warnings": []}
        context, tags = build_context(chunks)
        try:
            with ctx.span("llm_ms"):
                resp = deps.llm.invoke([
                    SystemMessage(content=build_system_prompt(state["practice_area"])),
                    HumanMessage(content=f"{SYNTH_INSTRUCTIONS}\n\nSources:\n{context}\n\nQuestion: {state['query']}")])
        except Exception as exc:  # timeout, rate limit, auth, provider outage: degrade, never fabricate an answer
            log.warning("synthesis LLM call failed: %s", type(exc).__name__)
            return {"answer": LLM_FAILED_ANSWER, "citations": [], "context_chunk_ids": [c.metadata["chunk_id"] for c in chunks],
                    "gaps": ["The language model was unavailable, so no answer was generated; the retrieved sources are listed "
                             "for manual review."], "citation_warnings": [],
                    "errors": [f"synthesize: LLM call failed ({type(exc).__name__}: {str(exc)[:200]})"]}
        answer, used, warnings = validate_citations(_text(resp), tags)
        gaps = extract_gaps(answer)
        if not used:
            warnings.append("answer contains no valid citation to a retrieved chunk")
            gaps.append("The answer could not be tied to any retrieved chunk; treat it as unverified.")
            answer = "> **Unverified:** no valid citation to a retrieved source survived validation.\n\n" + answer
        by_id = {c.metadata["chunk_id"]: c for c in chunks}
        inv = {c: t for t, c in tags.items()}
        citations = []
        for i, cid in enumerate(used, start=1):
            m = by_id[cid].metadata
            citations.append(Citation(citation_id=f"c{i}", chunk_id=cid, doc=m.get("doc_id", ""), page=m.get("page"),
                                      section=m.get("section") or next(iter(m.get("sections") or []), None),
                                      tag=inv[cid], quote=by_id[cid].page_content[:200]))
        return {"answer": answer, "citations": citations, "gaps": gaps, "citation_warnings": warnings,
                "context_chunk_ids": list(by_id)}

    return synthesize


def synthesize_passthrough(state: RAGState) -> dict[str, Any]:
    """Synthesis disabled: retrieval-only result (no answer)."""
    return {"answer": "", "citations": [], "gaps": ["Synthesis disabled: retrieval-only run."], "citation_warnings": []}
