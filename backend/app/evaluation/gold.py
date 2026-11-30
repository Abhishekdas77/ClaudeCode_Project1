"""Gold set loading and question selection (data/eval/gold.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

QTYPES = ("simple_keyword", "multi_hop", "vocab_mismatch")
AREAS = ("tax", "grc", "deal")


class GoldFact(BaseModel):
    """A ground-truth fact bound to a source document and section."""

    fact: str
    doc: str
    section: str
    evidence_quote: str


class GoldTriple(BaseModel):
    """A gold entity-relation triple over gold entity ids."""

    source: str
    predicate: str
    target: str


class GoldEntity(BaseModel):
    """Canonical gold entity with its surface forms."""

    name: str
    type: str
    aliases: list[str] = Field(default_factory=list)

    @property
    def surfaces(self) -> list[str]:
        return [self.name, *self.aliases]


class GoldQuestion(BaseModel):
    """One evaluation question."""

    qid: str
    practice_area: str
    type: str
    question: str
    ground_truth_answer: str
    facts: list[GoldFact] = Field(default_factory=list)
    gold_triples: list[GoldTriple] = Field(default_factory=list)
    answerable: bool = True
    status: str = "approved"


class GoldSet(BaseModel):
    """The whole gold file."""

    questions: list[GoldQuestion]
    entities: dict[str, GoldEntity] = Field(default_factory=dict)
    predicate_vocabulary: list[str] = Field(default_factory=list)
    notice: str = ""

    @property
    def unique_triples(self) -> list[GoldTriple]:
        seen: dict[tuple[str, str, str], GoldTriple] = {}
        for q in self.questions:
            for t in q.gold_triples:
                seen.setdefault((t.source, t.predicate, t.target), t)
        return list(seen.values())


def load_gold(path: Path | str, only_approved: bool = True) -> GoldSet:
    """Load gold.json; unapproved questions are dropped by default (architecture decision 4)."""
    raw: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    gold = GoldSet.model_validate({k: raw.get(k) for k in ("questions", "entities", "predicate_vocabulary", "notice")
                                   if raw.get(k) is not None})
    if only_approved:
        gold.questions = [q for q in gold.questions if q.status == "approved"]
    return gold


def filter_questions(questions: list[GoldQuestion], areas: list[str] | None = None, types: list[str] | None = None,
                     qids: list[str] | None = None) -> list[GoldQuestion]:
    """Keep the questions matching every given filter (``None`` / empty = no filter on that dimension), in gold order."""
    return [q for q in questions
            if (not areas or q.practice_area in areas) and (not types or q.type in types) and (not qids or q.qid in qids)]


def select_questions(questions: list[GoldQuestion], limit: int | None) -> list[GoldQuestion]:
    """Deterministic stratified sample for dry runs.

    Questions are drawn round-robin from (type, area) buckets ordered so that any prefix covers all
    three question types and all three practice areas as early as possible. ``None`` = all (gold order).
    """
    if limit is None or limit >= len(questions):
        return list(questions)
    buckets = [(QTYPES[j], AREAS[(i + j) % 3]) for i in range(3) for j in range(3)]
    queues = {b: [q for q in questions if (q.type, q.practice_area) == b] for b in buckets}
    other = [q for q in questions if (q.type, q.practice_area) not in queues]
    picked: list[GoldQuestion] = []
    while len(picked) < limit and (any(queues.values()) or other):
        for b in buckets:
            if queues[b] and len(picked) < limit:
                picked.append(queues[b].pop(0))
        while other and not any(queues.values()) and len(picked) < limit:
            picked.append(other.pop(0))
    return picked
