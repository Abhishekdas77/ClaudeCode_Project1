"""Offline, rule-based entity-relation extractor (NO LLM).

A deterministic stand-in for :class:`EntityRelationExtractor` so the pipeline can be run and
tested without API keys. It finds authorities, circulars, numbered provisions, acts,
penalties, monetary thresholds, parties and common compliance obligations with regexes and
derives a few relation types from sentence patterns and clause headings. Quality is much
lower than LLM extraction (no coreference, no paraphrase); results must be reported as
``extractor=heuristic``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document

from app.pipeline.entity_extraction import ChunkExtraction, Entity, Relation
from app.pipeline.legal_patterns import find_headings
from app.pipeline.tokenization import DEFAULT_ALIASES_PATH

_ACTS = r"(?:SITA|SKMD|SPMLA|SCA|SFEMA|SGST-R)"
_REF = re.compile(
    r"\b(?P<kind>Section|Rule|Paragraphs?|Para|Clause)\s+(?P<num>\d+(?:\.\d+)*[A-Za-z]{0,3}(?:\([A-Za-z0-9]+\))*)"
    rf"(?:\s+of\s+the\s+(?P<act>{_ACTS}))?")
_CIRCULAR = re.compile(r"\bCircular(?:\s+No\.)?\s+(SYN-[A-Z]+(?:-[A-Z]+)*-\d+/\d{4})")
_ACT = re.compile(rf"\b{_ACTS}\b")
_PENALTY = re.compile(r"\b[Pp]enalty (?:of|equal to|up to) (?:[^.;,]|(?<=\d),(?=\d)){3,60}")
_MONEY = re.compile(r"\bINR [\d,.]+(?: crore| lakh)?")
_PARTY = re.compile(r"\b(?:[A-Z][A-Za-z&]+ ){1,3}(?:Private Limited|Limited|Ltd)\b")
_TERMS = re.compile(r"\b(?:Form \d+[A-Z]*|Suspicious Transaction Report|Enhanced Due Diligence|Customer Due Diligence|"
                    r"Invoice Reference Number|Politically Exposed Persons?)\b")
_DEFINED = re.compile(r"\b(?:Buyer|Sellers|Target)\b")


def _authority_forms(path: Path = DEFAULT_ALIASES_PATH) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))["entities"]
    forms = {f for e in data if e["type"] == "Authority" for f in [e["name"], *e["aliases"]]}
    return sorted(forms, key=len, reverse=True)


class HeuristicExtractor:
    """Regex/pattern extractor with the same interface as the LLM extractor."""

    model_name = "heuristic-v1"

    def __init__(self, aliases_path: Path = DEFAULT_ALIASES_PATH) -> None:
        forms = "|".join(re.escape(f) for f in _authority_forms(aliases_path))
        self._auth = re.compile(rf"(?<![\w-])(?:{forms})(?![\w-])")
        self.stats = {"llm_calls": 0, "cache_hits": 0, "retries": 0, "failures": 0}

    # -- entities -------------------------------------------------------
    def _mentions(self, text: str, doc_id: str) -> list[tuple[int, int, Entity]]:
        found: list[tuple[int, int, Entity]] = []

        def add(m: re.Match[str], name: str, type_: str) -> None:
            found.append((m.start(), m.end(), Entity(name=name, type=type_)))  # type: ignore[arg-type]

        for m in self._auth.finditer(text):
            add(m, m.group(0), "Authority")
        for m in _CIRCULAR.finditer(text):
            add(m, f"Circular {m.group(1)}", "Circular")
        for m in _REF.finditer(text):
            kind, num, act = m.group("kind"), m.group("num"), m.group("act")
            if kind in ("Clause", "Para", "Paragraph", "Paragraphs") and not act:
                add(m, f"{kind.rstrip('s') if kind == 'Paragraphs' else kind} {num} [{doc_id}]", "Clause")
            else:
                add(m, m.group(0), "Statute/Section")
        for m in _ACT.finditer(text):
            add(m, m.group(0), "Statute/Section")
        for m in _PENALTY.finditer(text):
            add(m, m.group(0), "Penalty")
        for m in _MONEY.finditer(text):
            add(m, m.group(0), "Threshold")
        for m in _PARTY.finditer(text):
            add(m, m.group(0), "Party")
        for m in _DEFINED.finditer(text):
            add(m, m.group(0), "Party")
        for m in _TERMS.finditer(text):
            add(m, m.group(0), "Obligation")
        return sorted(found, key=lambda t: t[0])

    # -- relations ------------------------------------------------------
    def _relations(self, text: str, mentions: list[tuple[int, int, Entity]], doc_id: str) -> list[Relation]:
        rels: dict[tuple[str, str, str], Relation] = {}

        def link(s: Entity, p: str, t: Entity) -> None:
            if s.name != t.name:
                rels[(s.name, p, t.name)] = Relation(source=s.name, relation=p, target=t.name)

        circulars = [e for _, _, e in mentions if e.type == "Circular"]
        # sentence-level rules
        pos = 0
        for sent in re.split(r"(?<=[.;])\s+|\n+", text):
            start = text.find(sent, pos)
            pos = start + len(sent) if start >= 0 else pos
            ents = [e for a, b, e in mentions if start <= a and b <= start + len(sent)]
            low = sent.lower()
            auths = [e for e in ents if e.type == "Authority"]
            circ = [e for e in ents if e.type == "Circular"]
            secs = [e for e in ents if e.type == "Statute/Section"]
            if "issued by" in low:
                for a in auths[:1]:
                    for c in (circ or (circulars[:1] if "circular" in low else [])):
                        link(a, "ISSUES", c)
            if "supersede" in low and len(circ) >= 2:
                link(circ[0], "SUPERSEDES", circ[1])
            if circulars and (verb := next((v for k, v in (("amend", "AMENDS"), ("clarif", "CLARIFIES")) if k in low), None)):
                for s in secs[:1]:
                    link(circulars[0], verb, s)
            if (cut := low.find("penalty")) >= 0:
                # provision named after 'penalty' imposes it for the breached provision named before
                placed = [(a, e) for a, b, e in mentions if e.type == "Statute/Section" and start <= a < start + len(sent)]
                after = [e for a, e in placed if a - start > cut]
                before = [e for a, e in placed if a - start <= cut]
                if after and before:
                    link(after[0], "IMPOSES_PENALTY", before[-1])
        # heading rule: a clause/para heading REFERS_TO the provisions cited in its body
        heads = find_headings(text)
        for i, (off, label) in enumerate(heads):
            end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
            holder = Entity(name=f"{label} [{doc_id}]", type="Clause")
            for a, b, e in mentions:
                if off <= a < end and e.type in ("Statute/Section", "Circular", "Authority", "Clause") and e.name != holder.name:
                    link(holder, "REFERS_TO", e)
        return list(rels.values())

    # -- API ------------------------------------------------------------
    def extract_chunk(self, chunk: Document) -> ChunkExtraction:
        """Extract one chunk (never fails; may return empty lists)."""
        text, doc_id = chunk.page_content, str(chunk.metadata.get("doc_id", "doc"))
        chunk_id = str(chunk.metadata.get("chunk_id") or hashlib.sha1(text.encode()).hexdigest()[:12])
        mentions = self._mentions(text, doc_id)
        rels = self._relations(text, mentions, doc_id)
        # heading holders become entities too (so relations have endpoints)
        entities: dict[str, Entity] = {e.name: e for _, _, e in mentions}
        for r in rels:
            entities.setdefault(r.source, Entity(name=r.source, type="Clause"))
        rels = [r.model_copy(update={"evidence_chunk_id": chunk_id}) for r in rels]
        return ChunkExtraction(chunk_id=chunk_id, entities=list(entities.values()), relations=rels)

    def extract_chunks(self, chunks: Sequence[Document]) -> list[ChunkExtraction]:
        """Extract many chunks."""
        return [self.extract_chunk(c) for c in chunks]

