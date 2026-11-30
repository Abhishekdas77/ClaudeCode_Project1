"""Step 2a: clause-aware, token-length chunking (default 600 tokens / 60 overlap).

Uses ``RecursiveCharacterTextSplitter`` with regex separators that try, in order, to
break at clause headings (Section/Rule/Clause/Article/...), numbered sub-clauses,
paragraphs, then sentences -- so a clause is only split mid-sentence when it is longer
than ``chunk_size`` tokens. Length is measured with the bge-large-en-v1.5 tokenizer.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Hyperparams, get_settings
from app.pipeline.ingestion import sha256_text
from app.pipeline.legal_patterns import CLAUSE_SEPARATORS, find_headings
from app.pipeline.tokenization import BgeTokenizer


def build_splitter(
    chunk_size: int, chunk_overlap: int, length_function: Callable[[str], int],
    clause_aware: bool = True,
) -> RecursiveCharacterTextSplitter:
    """Build the splitter. ``clause_aware=False`` gives a plain paragraph/word splitter."""
    if clause_aware:
        return RecursiveCharacterTextSplitter(
            separators=CLAUSE_SEPARATORS, is_separator_regex=True, keep_separator="start",
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=length_function,
            strip_whitespace=True,
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=length_function,
        strip_whitespace=True,
    )


def locate_chunks(text: str, parts: Sequence[str]) -> list[int]:
    """Return the start offset of each chunk in ``text`` (chunks are in document order).

    LangChain's ``add_start_index`` assumes a character-length overlap and returns -1 with
    token-based lengths, so offsets are located here with a forward-moving search.
    """
    starts: list[int] = []
    cursor = 0
    for part in parts:
        pos = text.find(part, cursor)
        if pos < 0:  # whitespace differences: fall back to a search from the beginning
            pos = max(text.find(part), 0)
        starts.append(pos)
        cursor = pos + 1
    return starts


def make_chunk_id(doc_id: str, page: int | None, start: int, text: str) -> str:
    """Deterministic chunk id: ``<doc_id>#<page|-><start>-<hash8>``."""
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}#p{page if page is not None else 0}-{start}-{h}"


def _page_lookup(offsets: list[tuple[int, int | None]]) -> Callable[[int], int | None]:
    """Return a function mapping a character offset to its source page."""
    def page_at(pos: int) -> int | None:
        return [p for off, p in offsets if off <= pos][-1]
    return page_at


def _merge_pages(docs: Sequence[Document]) -> list[tuple[str, Document, list[tuple[int, int | None]]]]:
    """Merge consecutive pages of one document so clauses spanning a page break stay whole.

    Returns ``(text, first_doc, [(char_offset, page), ...])`` units. Non-paged Documents
    (DOCX, JSON/CSV rows) are never merged.
    """
    units: list[tuple[str, Document, list[tuple[int, int | None]]]] = []
    for d in docs:
        page = d.metadata.get("page")
        if units and page is not None:
            text, first, offs = units[-1]
            prev = first.metadata
            if prev.get("page") is not None and prev["doc_id"] == d.metadata["doc_id"]:
                heads = find_headings(d.page_content)
                sep = "\n\n" if heads and heads[0][0] == 0 else " "
                units[-1] = (text + sep + d.page_content, first, [*offs, (len(text) + len(sep), page)])
                continue
        units.append((d.page_content, d, [(0, page)]))
    return units


def chunk_documents(
    docs: Sequence[Document],
    hyperparams: Hyperparams | None = None,
    tokenizer: BgeTokenizer | None = None,
    clause_aware: bool = True,
) -> list[Document]:
    """Split Documents into chunks and add chunk-level provenance.

    Pages of the same PDF are merged first so a clause that runs over a page break is not
    cut. Added metadata: ``chunk_id``, ``chunk_index`` (within the document), ``start_index``,
    ``token_count``, ``content_hash`` (of the chunk text), ``page`` (page where the chunk
    starts) and ``pages`` (all pages it spans), ``section`` (heading in effect where the
    chunk starts) and ``sections`` (headings starting inside it).
    """
    hp = hyperparams or get_settings().hyperparams
    tok = tokenizer or BgeTokenizer()
    splitter = build_splitter(hp.chunk_size, hp.chunk_overlap, tok.count, clause_aware)

    chunks: list[Document] = []
    counters: dict[str, int] = {}
    for text, first, offsets in _merge_pages(docs):
        heads = find_headings(text)
        parts = splitter.split_text(text)
        for part, start in zip(parts, locate_chunks(text, parts)):
            end = start + len(part)
            page_at = _page_lookup(offsets)
            spanned = {page_at(start), page_at(max(start, end - 1))} | {p for off, p in offsets if start <= off < end}
            before = [lab for off, lab in heads if off <= start]
            did = first.metadata["doc_id"]
            idx = counters[did] = counters.get(did, -1) + 1
            piece = Document(page_content=part, metadata={
                **first.metadata,
                "start_index": start, "chunk_index": idx, "token_count": tok.count(part),
                "chunk_size": hp.chunk_size, "chunk_overlap": hp.chunk_overlap,  # what built this chunk (index staleness check)
                "chunk_id": make_chunk_id(did, page_at(start), start, part),
                "content_hash": sha256_text(part),
                "page": page_at(start), "pages": sorted(p for p in spanned if p is not None),
                "section": before[-1] if before else first.metadata.get("section"),
                "sections": [lab for off, lab in heads if start <= off < end],
            })
            chunks.append(piece)
    return chunks


@dataclass(frozen=True)
class ClauseIntegrity:
    """How many clauses survive chunking intact (entirely inside one chunk)."""

    total: int
    intact: int
    oversize: int  # clauses longer than chunk_size (cannot be intact by construction)
    broken: list[str]

    @property
    def ratio(self) -> float:
        """Intact fraction among clauses that *could* fit in one chunk."""
        eligible = self.total - self.oversize
        return 1.0 if eligible <= 0 else self.intact / eligible


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clause_integrity(
    clauses: Sequence[str], chunks: Sequence[Document], chunk_size: int, tokenizer: BgeTokenizer,
) -> ClauseIntegrity:
    """Measure clause integrity: is each clause's full text inside at least one chunk?

    Clauses longer than ``chunk_size`` tokens are counted as ``oversize`` and excluded from
    the ratio because they cannot fit in a single chunk.
    """
    haystacks = [_norm(c.page_content) for c in chunks]
    intact = oversize = 0
    broken: list[str] = []
    for clause in clauses:
        c = _norm(clause)
        if tokenizer.count(c) > chunk_size:
            oversize += 1
        elif any(c in h for h in haystacks):
            intact += 1
        else:
            broken.append(c[:60])
    return ClauseIntegrity(len(clauses), intact, oversize, broken)
