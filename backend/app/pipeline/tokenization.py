"""Step 3: bge tokenizer wrapper and entity normaliser / alias resolver.

* :class:`BgeTokenizer` counts sub-word tokens exactly as bge-large-en-v1.5 does and
  checks the 512-token input limit (510 content tokens + [CLS]/[SEP]).
* :class:`EntityRegistry` maps surface forms to canonical entities
  (``CBDT`` = ``Income Tax Dept`` = ``Tax Authority`` -> one node) using, in order:
  exact/alias lookup -> structured section/clause keys -> acronym-of-canonical ->
  fuzzy string match (guarded so ``Section 143A`` never merges with ``Section 143B``).
* :func:`normalise_extractions` applies the registry to per-chunk extraction results.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from pydantic import BaseModel, Field

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
MAX_SEQ_LEN = 512
SPECIAL_TOKENS = 2  # [CLS] + [SEP]
DEFAULT_ALIASES_PATH = Path(__file__).with_name("aliases.json")


# ----------------------------------------------------------------- tokenizer
class TokenCheck(BaseModel):
    """Result of checking a text against the model input limit."""

    n_tokens: int = Field(description="Content tokens (no special tokens)")
    limit: int = Field(MAX_SEQ_LEN, description="Model max sequence length")
    fits: bool
    overflow: int = Field(description="Tokens beyond the limit (0 if it fits)")


@lru_cache(maxsize=4)
def _load_hf_tokenizer(model_name: str) -> Any:
    """Load the HF tokenizer, preferring the local cache, then the network."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name)


class BgeTokenizer:
    """Thin wrapper over the bge-large-en-v1.5 WordPiece tokenizer."""

    def __init__(self, model_name: str = DEFAULT_MODEL, tokenizer: Any | None = None) -> None:
        self.model_name = model_name
        self._tok = tokenizer

    @property
    def tok(self) -> Any:
        """The underlying HF tokenizer (loaded lazily)."""
        if self._tok is None:
            self._tok = _load_hf_tokenizer(self.model_name)
        return self._tok

    @property
    def max_content_tokens(self) -> int:
        """Max content tokens that fit once [CLS]/[SEP] are added."""
        return MAX_SEQ_LEN - SPECIAL_TOKENS

    def tokenize(self, text: str) -> list[str]:
        """Return WordPiece sub-word tokens (no special tokens)."""
        return list(self.tok.tokenize(text))

    def count(self, text: str) -> int:
        """Number of content tokens in ``text``."""
        if not text:
            return 0
        return len(self.tok(text, add_special_tokens=False, verbose=False)["input_ids"])

    __call__ = count  # usable directly as a splitter length_function

    def windows(self, text: str, max_tokens: int | None = None, overlap: int = 64) -> list[str]:
        """Split ``text`` into overlapping windows of at most ``max_tokens`` content tokens.

        Used to embed chunks longer than the 510-token model limit (windows are embedded
        separately, then mean-pooled). Returns ``[text]`` when it already fits.
        """
        limit = max_tokens or self.max_content_tokens
        if not 0 <= overlap < limit:
            raise ValueError("overlap must be in [0, max_tokens)")
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        offsets = enc["offset_mapping"]
        if len(offsets) <= limit:
            return [text]
        out: list[str] = []
        step = limit - overlap
        for start in range(0, len(offsets), step):
            end = min(start + limit, len(offsets))
            out.append(text[offsets[start][0]:offsets[end - 1][1]])
            if end == len(offsets):
                break
        return out

    def check(self, text: str) -> TokenCheck:
        """Check ``text`` against the 512-token limit (counting [CLS]/[SEP])."""
        n = self.count(text)
        over = max(0, n + SPECIAL_TOKENS - MAX_SEQ_LEN)
        return TokenCheck(n_tokens=n, fits=over == 0, overflow=over)


# ------------------------------------------------------------ normalisation
def _fold(text: str) -> str:
    """Lower-case, strip accents/punctuation, collapse spaces, drop a leading 'the'."""
    s = unicodedata.normalize("NFKC", text).lower().replace("&", " and ")
    s = re.sub(r"[^\w\s/\-]", " ", s)
    s = re.sub(r"[\s_]+", " ", s).strip()
    return re.sub(r"^the ", "", s)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _fold(text)).strip("-") or "entity"


def _digit_runs(text: str) -> list[str]:
    return sorted(re.findall(r"\d+", text))


_KIND = {"section": "Section", "sec": "Section", "s": "Section", "rule": "Rule", "clause": "Clause",
         "article": "Article", "paragraph": "Paragraph", "para": "Paragraph", "regulation": "Regulation"}
_SECTION_RE = re.compile(
    r"^(?:(?P<act0>[a-z][a-z\-]{1,12})\s+)?"
    r"(?P<kind>section|sec|s|rule|clause|article|paragraph|para|regulation)\b\.?\s*"
    r"(?P<num>\d+(?:\.\d+)*[a-z]{0,3}(?:\([a-z0-9]+\))*)"
    r"(?:\s*(?:of|under|,)\s*(?:the\s+)?(?P<act>[a-z][a-z0-9\-\s]*))?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SectionKey:
    """Structured identity of a numbered provision."""

    kind: str
    num: str
    act: str | None = None

    @property
    def display(self) -> str:
        base = f"{self.kind} {self.num}"
        return f"{base} of {self.act}" if self.act else base


def parse_section(name: str) -> SectionKey | None:
    """Parse ``'Sec. 143A of the SITA'`` / ``'SPMLA Section 13'`` into a :class:`SectionKey`."""
    m = _SECTION_RE.match(_clean_section(name))
    if not m:
        return None
    act = (m.group("act") or m.group("act0") or "").strip()
    return SectionKey(
        kind=_KIND[m.group("kind").lower()],
        num=m.group("num").upper(),
        act=act.upper() if act else None,
    )


def _clean_section(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).strip()
    s = re.sub(r"\b(sec|s)\.", r"\1 ", s, flags=re.IGNORECASE)  # 'Sec.143A' -> 'Sec 143A'
    return re.sub(r"\s+", " ", s)


@dataclass
class CanonicalEntity:
    """A resolved entity node."""

    entity_id: str
    name: str
    type: str
    aliases: set[str] = field(default_factory=set)
    section: SectionKey | None = None
    mentions: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class Resolution:
    """Outcome of resolving one surface form."""

    entity_id: str
    name: str
    type: str
    method: str  # exact | section | acronym | fuzzy | new
    score: float = 1.0


class EntityRegistry:
    """Canonical-name registry with alias, structured-section and fuzzy resolution."""

    def __init__(self, fuzzy_threshold: float = 0.88, fuzzy: bool = True) -> None:
        self.fuzzy_threshold = fuzzy_threshold
        self.fuzzy = fuzzy
        self.entities: dict[str, CanonicalEntity] = {}
        self._alias: dict[str, str] = {}  # folded surface -> entity_id
        self._sections: dict[SectionKey, str] = {}

    # -- construction ---------------------------------------------------
    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_ALIASES_PATH, **kwargs: Any) -> EntityRegistry:
        """Load seed entities from a JSON file (``{"entities": [{name,type,aliases}]}``)."""
        reg = cls(**kwargs)
        for e in json.loads(Path(path).read_text(encoding="utf-8"))["entities"]:
            reg.register(e["name"], e["type"], e.get("aliases", []))
        return reg

    def register(self, name: str, type: str, aliases: Iterable[str] = ()) -> str:
        """Add (or extend) a canonical entity and return its id."""
        key = parse_section(name) if type in ("Statute/Section", "Clause") else None
        eid = self._alias.get(_fold(name))
        if eid is None:
            eid = _slug(name) if key is None else _slug(key.display)
            self.entities[eid] = CanonicalEntity(eid, name, type, {name}, key)
            self._alias[_fold(name)] = eid
            if key:
                self._sections[key] = eid
        ent = self.entities[eid]
        for a in aliases:
            ent.aliases.add(a)
            self._alias.setdefault(_fold(a), eid)
        return eid

    # -- resolution -----------------------------------------------------
    def _act_short(self, act: str | None) -> str | None:
        """Map an act mention to its registered acronym (e.g. 'income tax act' -> 'SITA')."""
        if not act:
            return None
        eid = self._alias.get(_fold(act))
        if eid:
            acr = [a for a in self.entities[eid].aliases if a.isupper() and len(a) <= 8]
            return sorted(acr)[0] if acr else act.upper()
        return act.upper()

    def _acronym_match(self, folded: str, raw: str) -> str | None:
        if not (raw.isupper() and 2 <= len(raw) <= 8):
            return None
        for eid, ent in self.entities.items():
            words = [w for w in re.findall(r"[A-Za-z]+", ent.name) if w.lower() not in {"of", "the", "and"}]
            if "".join(w[0] for w in words).upper() == raw:
                return eid
        return None

    def _fuzzy_match(self, folded: str) -> tuple[str, float] | None:
        best: tuple[str, float] | None = None
        for alias, eid in self._alias.items():
            if _digit_runs(alias) != _digit_runs(folded) or parse_section(alias):
                continue
            score = SequenceMatcher(None, folded, alias).ratio()
            if score >= self.fuzzy_threshold and (best is None or score > best[1]):
                best = (eid, score)
        return best

    def resolve(self, name: str, type: str | None = None, create: bool = True) -> Resolution | None:
        """Resolve ``name`` to a canonical entity; create a new one when unknown and ``create``."""
        raw = name.strip()
        folded = _fold(raw)
        if (eid := self._alias.get(folded)) is not None:
            return self._res(eid, "exact")

        key = parse_section(raw)
        if key is not None:
            act = self._act_short(key.act)
            qualified = SectionKey(key.kind, key.num, act)
            if qualified in self._sections:
                return self._res(self._sections[qualified], "section")
            if act is None:  # bare 'Section 143A': unique match across registered acts
                same = [e for k, e in self._sections.items() if (k.kind, k.num) == (key.kind, key.num)]
                if len(same) == 1:
                    self._alias[folded] = same[0]
                    return self._res(same[0], "section")
            elif (bare := SectionKey(key.kind, key.num, None)) in self._sections:
                # a bare entry exists and the qualified one is new: upgrade the bare entry
                eid = self._sections.pop(bare)
                ent = self.entities[eid]
                ent.section, ent.name = qualified, qualified.display
                self._sections[qualified] = eid
                ent.aliases.add(raw)
                self._alias[folded] = eid
                return self._res(eid, "section")
            if not create:
                return None
            eid = self.register(qualified.display, type or "Statute/Section")
            self.entities[eid].aliases.add(raw)
            self._alias[folded] = eid
            return self._res(eid, "new")

        if (eid := self._acronym_match(folded, raw)) is not None:
            self._alias[folded] = eid
            self.entities[eid].aliases.add(raw)
            return self._res(eid, "acronym")
        if self.fuzzy and (hit := self._fuzzy_match(folded)):
            self._alias[folded] = hit[0]
            self.entities[hit[0]].aliases.add(raw)
            return self._res(hit[0], "fuzzy", hit[1])
        if not create:
            return None
        eid = self.register(raw, type or "Party")
        return self._res(eid, "new")

    def _res(self, eid: str, method: str, score: float = 1.0) -> Resolution:
        e = self.entities[eid]
        return Resolution(eid, e.name, e.type, method, score)


# --------------------------------------------------- normalise extractions
class CanonicalRelation(BaseModel):
    """A deduplicated relation between canonical entities."""

    source_id: str
    relation: str
    target_id: str
    evidence_chunk_ids: list[str]


class NormalisedGraph(BaseModel):
    """Entities and relations after alias resolution."""

    entities: list[dict[str, Any]]
    relations: list[CanonicalRelation]
    resolutions: dict[str, str] = Field(default_factory=dict, description="surface -> entity_id")


def normalise_extractions(
    extractions: Sequence[Any],
    registry: EntityRegistry | None = None,
    on_resolve: Callable[[str, Resolution], None] | None = None,
) -> NormalisedGraph:
    """Resolve per-chunk extraction results into one canonical graph.

    Args:
        extractions: Objects with ``chunk_id``, ``entities`` (name/type/aliases) and
            ``relations`` (source/relation/target) -- i.e. ``ChunkExtraction``.
        registry: Registry to use (a fresh seeded one when ``None``).
        on_resolve: Optional callback ``(surface, Resolution)`` for audit logging.
    """
    reg = registry or EntityRegistry.from_json()
    surfaces: dict[str, str] = {}
    mentions: dict[str, list[dict[str, str]]] = defaultdict(list)

    # qualified provisions first so bare 'Section 143A' can bind to them uniquely
    items = [(x.chunk_id, e) for x in extractions for e in x.entities]
    items.sort(key=lambda it: 0 if (k := parse_section(it[1].name)) and k.act else 1)
    for chunk_id, ent in items:
        for surface in [ent.name, *ent.aliases]:
            if surface in surfaces:
                continue
            res = reg.resolve(surface, ent.type)
            assert res is not None
            surfaces[surface] = res.entity_id
            if surface != reg.entities[res.entity_id].name:  # keep every surface form findable (entity linking)
                reg.entities[res.entity_id].aliases.add(surface)
            if on_resolve:
                on_resolve(surface, res)
        eid = surfaces[ent.name]
        reg.entities[eid].aliases.update(a for a in ent.aliases)
        mentions[eid].append({"chunk_id": chunk_id, "surface": ent.name})

    evidence: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for x in extractions:
        for r in x.relations:
            s, t = surfaces.get(r.source), surfaces.get(r.target)
            if s is None:
                s = reg.resolve(r.source).entity_id  # type: ignore[union-attr]
            if t is None:
                t = reg.resolve(r.target).entity_id  # type: ignore[union-attr]
            if s != t:
                evidence[(s, r.relation, t)].add(r.evidence_chunk_id or x.chunk_id)

    used = set(mentions) | {i for k in evidence for i in (k[0], k[2])}
    entities = [
        {"entity_id": e.entity_id, "name": e.name, "type": e.type,
         "aliases": sorted(e.aliases - {e.name}), "mentions": mentions.get(e.entity_id, [])}
        for e in reg.entities.values() if e.entity_id in used
    ]
    relations = [CanonicalRelation(source_id=s, relation=p, target_id=t, evidence_chunk_ids=sorted(ev))
                 for (s, p, t), ev in sorted(evidence.items())]
    return NormalisedGraph(entities=entities, relations=relations, resolutions=surfaces)
