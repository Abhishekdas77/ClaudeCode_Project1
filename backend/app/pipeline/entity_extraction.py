"""Step 2b: LLM-guided entity-relation extraction per chunk (structured output).

Design points
* Pydantic schemas ``Entity{name,type,aliases}`` / ``Relation{source,relation,target,
  evidence_chunk_id}`` are passed to ``llm.with_structured_output``.
* Retries: schema/parse/LLM errors are retried up to ``max_retries`` times with the previous
  error fed back to the model; a chunk that still fails is reported (not silently empty).
* Validation after parsing (zero-hallucination): entities must be grounded in the chunk text,
  relation types must be in the controlled vocabulary, relation endpoints must be extracted
  entities, and ``evidence_chunk_id`` is always forced to the chunk actually processed.
* Disk cache keyed by ``sha256(prompt_version | model | chunk text)``; failures are never cached.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError, field_validator

log = logging.getLogger(__name__)

PROMPT_VERSION = "v1"
EntityType = Literal["Authority", "Statute/Section", "Circular", "Obligation", "Penalty", "Party",
                     "Clause", "Threshold"]
ENTITY_TYPES: tuple[str, ...] = EntityType.__args__  # type: ignore[attr-defined]
RELATION_VOCAB: tuple[str, ...] = (
    "AMENDS", "CLARIFIES", "REFERS_TO", "ADMINISTERED_BY", "IMPOSES_PENALTY", "REQUIRES", "EXEMPTS",
    "MAPS_TO_CONTROL", "INDEMNIFIES", "TRIGGERS", "LIMITS", "DEFINES", "ISSUES", "SUPERSEDES", "ACQUIRES",
)
_TYPE_SYNONYMS = {
    "statute": "Statute/Section", "section": "Statute/Section", "statute/section": "Statute/Section",
    "law": "Statute/Section", "act": "Statute/Section", "rule": "Statute/Section",
    "regulation": "Statute/Section", "authority": "Authority", "regulator": "Authority",
    "circular": "Circular", "obligation": "Obligation", "penalty": "Penalty", "party": "Party",
    "organization": "Party", "organisation": "Party", "company": "Party", "clause": "Clause",
    "threshold": "Threshold", "limit": "Threshold",
}


class Entity(BaseModel):
    """An entity mentioned in a chunk."""

    name: str = Field(min_length=1)
    type: EntityType
    aliases: list[str] = Field(default_factory=list)

    @field_validator("type", mode="before")
    @classmethod
    def _coerce_type(cls, v: Any) -> Any:
        return _TYPE_SYNONYMS.get(str(v).strip().lower(), v)

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class Relation(BaseModel):
    """A directed relation between two entities of the same chunk."""

    source: str
    relation: str
    target: str
    evidence_chunk_id: str = ""

    @field_validator("relation")
    @classmethod
    def _norm_relation(cls, v: str) -> str:
        return re.sub(r"[\s\-]+", "_", v.strip()).upper()


class ExtractionResult(BaseModel):
    """Schema handed to ``with_structured_output``."""

    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)


class ChunkExtraction(BaseModel):
    """Validated extraction for one chunk."""

    chunk_id: str
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    from_cache: bool = False
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class ExtractionError(RuntimeError):
    """Raised when a chunk cannot be extracted after all retries."""


SYSTEM_PROMPT = f"""You extract a knowledge graph from one chunk of an Indian tax / risk-compliance / \
deal-advisory document.

Entity types (use exactly one per entity): {", ".join(ENTITY_TYPES)}.
- Authority: regulators/tax bodies (CBDT, RBI, FIU). Statute/Section: Acts, Rules, numbered \
sections/paragraphs. Circular: circulars/notifications. Obligation: duties/filings/controls. \
Penalty: penalties/interest. Party: companies/persons/contract parties. Clause: contract clauses. \
Threshold: monetary/percentage limits.
Relation types (use exactly one): {", ".join(RELATION_VOCAB)}.
Rules:
1. Use ONLY the chunk text. Never add outside knowledge.
2. Entity `name` must appear in the chunk text exactly as written (keep section numbers verbatim). \
Put other surface forms/acronyms that also appear in the chunk in `aliases`.
3. Every relation's `source` and `target` must be the `name` of an entity you extracted.
4. Leave `evidence_chunk_id` empty; it is filled in for you.
5. If nothing qualifies return empty lists."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class EntityRelationExtractor:
    """Extract entities/relations from chunks with retry, validation and disk caching."""

    def __init__(
        self,
        llm: Any,
        *,
        cache_dir: Path | str | None = None,
        model_name: str = "unknown",
        max_retries: int = 2,
        backoff_s: float = 0.5,
        require_grounding: bool = True,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """
        Args:
            llm: LangChain chat model (anything with ``with_structured_output(schema).invoke``).
            cache_dir: Directory for the on-disk cache (``None`` disables caching).
            model_name: Included in the cache key so changing model invalidates the cache.
            max_retries: Extra attempts after the first failure.
            backoff_s: Linear back-off between attempts (``sleep(backoff_s * attempt)``).
            require_grounding: Drop entities whose name/aliases are not found in the chunk.
            sleep: Injected for tests.
        """
        self._structured = llm.with_structured_output(ExtractionResult)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model_name = model_name
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.require_grounding = require_grounding
        self._sleep = sleep
        self.stats = {"llm_calls": 0, "cache_hits": 0, "retries": 0, "failures": 0}
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- cache ----------------------------------------------------------
    def cache_key(self, text: str) -> str:
        """Cache key for a chunk text (changes with prompt version and model)."""
        raw = f"{PROMPT_VERSION}|{self.model_name}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path | None:
        return self.cache_dir / f"{key}.json" if self.cache_dir else None

    def _cache_read(self, key: str) -> ExtractionResult | None:
        path = self._cache_path(key)
        if path and path.exists():
            try:
                return ExtractionResult.model_validate_json(path.read_text(encoding="utf-8"))
            except (ValidationError, ValueError):
                log.warning("Corrupt cache entry %s ignored", path.name)
        return None

    def _cache_write(self, key: str, result: ExtractionResult) -> None:
        path = self._cache_path(key)
        if path:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(result.model_dump_json(), encoding="utf-8")
            tmp.replace(path)  # atomic: never leaves a half-written entry

    # -- extraction -----------------------------------------------------
    def _call_llm(self, text: str, last_error: str | None) -> ExtractionResult:
        user = f"Chunk text:\n\"\"\"\n{text}\n\"\"\""
        if last_error:
            user += f"\n\nYour previous answer was invalid ({last_error}). Return a valid answer."
        self.stats["llm_calls"] += 1
        raw = self._structured.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)])
        if raw is None:
            raise ValueError("model returned no structured output")
        return raw if isinstance(raw, ExtractionResult) else ExtractionResult.model_validate(raw)

    def _sanitise(self, text: str, result: ExtractionResult) -> tuple[ExtractionResult, list[str]]:
        """Apply grounding / vocabulary / endpoint validation; return result + warnings."""
        warnings: list[str] = []
        body = _norm(text)
        merged: dict[str, Entity] = {}
        for e in result.entities:
            forms = [e.name, *e.aliases]
            if self.require_grounding and not any(_norm(f) in body for f in forms):
                warnings.append(f"dropped ungrounded entity {e.name!r}")
                continue
            key = _norm(e.name)
            kept_aliases = [a for a in e.aliases if _norm(a) != key
                            and (not self.require_grounding or _norm(a) in body)]
            if key in merged:
                merged[key].aliases = sorted({*merged[key].aliases, *kept_aliases})
            else:
                merged[key] = Entity(name=e.name, type=e.type, aliases=sorted(set(kept_aliases)))
        lookup = {_norm(f): ent.name for ent in merged.values() for f in [ent.name, *ent.aliases]}
        relations: dict[tuple[str, str, str], Relation] = {}
        for r in result.relations:
            if r.relation not in RELATION_VOCAB:
                warnings.append(f"dropped relation with unknown type {r.relation!r}")
                continue
            s, t = lookup.get(_norm(r.source)), lookup.get(_norm(r.target))
            if s is None or t is None or s == t:
                warnings.append(f"dropped relation {r.source!r}-{r.relation}->{r.target!r}: bad endpoints")
                continue
            relations[(s, r.relation, t)] = Relation(source=s, relation=r.relation, target=t)
        return ExtractionResult(entities=list(merged.values()), relations=list(relations.values())), warnings

    def extract_text(self, text: str) -> tuple[ExtractionResult, list[str], bool]:
        """Extract from raw chunk text. Returns ``(result, warnings, from_cache)``.

        Raises:
            ExtractionError: after ``max_retries`` failed attempts.
        """
        key = self.cache_key(text)
        if (cached := self._cache_read(key)) is not None:
            self.stats["cache_hits"] += 1
            return cached, [], True
        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                self.stats["retries"] += 1
                self._sleep(self.backoff_s * attempt)
            try:
                result, warnings = self._sanitise(text, self._call_llm(text, last_error))
            except Exception as exc:  # parse/validation/transport errors are all retryable
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                log.warning("extraction attempt %d failed: %s", attempt + 1, last_error)
                continue
            self._cache_write(key, result)
            return result, warnings, False
        self.stats["failures"] += 1
        raise ExtractionError(f"extraction failed after {self.max_retries + 1} attempts: {last_error}")

    def extract_chunk(self, chunk: Document) -> ChunkExtraction:
        """Extract one chunk; relations are stamped with the chunk's ``chunk_id``."""
        chunk_id = str(chunk.metadata.get("chunk_id") or hashlib.sha1(chunk.page_content.encode()).hexdigest()[:12])
        try:
            result, warnings, cached = self.extract_text(chunk.page_content)
        except ExtractionError as exc:
            return ChunkExtraction(chunk_id=chunk_id, error=str(exc))
        rels = [r.model_copy(update={"evidence_chunk_id": chunk_id}) for r in result.relations]
        return ChunkExtraction(chunk_id=chunk_id, entities=result.entities, relations=rels,
                               from_cache=cached, warnings=warnings)

    def extract_chunks(self, chunks: Sequence[Document]) -> list[ChunkExtraction]:
        """Extract many chunks; failures are reported per chunk via ``error``."""
        return [self.extract_chunk(c) for c in chunks]


def dump_extractions(extractions: Sequence[ChunkExtraction], path: Path | str) -> None:
    """Write extraction results as JSON (for inspection / later indexing)."""
    Path(path).write_text(json.dumps([e.model_dump() for e in extractions], indent=2), encoding="utf-8")
