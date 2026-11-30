"""Step 1: load PDF / DOCX / JSON / CSV files into standardised LangChain Documents.

Every Document carries provenance metadata::

    doc_id, filename, source, doc_type, loader, page (int | None), section,
    sections (headings that start on this page/part), practice_area,
    ingest_timestamp (UTC ISO-8601), content_hash (sha256 of page_content),
    file_sha256 (sha256 of the file bytes)

PDFs use ``UnstructuredPDFLoader`` when it (and its system dependencies) work and fall
back to PyPDF otherwise. DOCX uses python-docx (to keep heading structure) with
``Docx2txtLoader`` as a fallback. JSON/CSV produce one Document per record.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import math
import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from langchain_core.documents import Document

from app.pipeline.legal_patterns import find_headings, reflow

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".json", ".csv"}
PRACTICE_AREAS = ("tax", "grc", "deal")
UNSPECIFIED = "unspecified"
_LABEL_KEYS = ("row_id", "id", "section", "name")
_RECORD_KEYS = ("rows", "records", "data", "items")


def sha256_bytes(data: bytes) -> str:
    """Hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Hex sha256 of ``text`` (UTF-8)."""
    return sha256_bytes(text.encode("utf-8"))


def make_doc_id(path: Path) -> str:
    """Stable document id derived from the file name stem."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)


def infer_practice_area(path: Path) -> str:
    """Infer ``tax|grc|deal`` from a ``..._<area>_...`` file name, else ``'unspecified'``."""
    m = re.search(r"(?:^|[_\-\s])(tax|grc|deal|deals)(?:[_\-\s.]|$)", path.stem.lower())
    if not m:
        return UNSPECIFIED
    return "deal" if m.group(1) == "deals" else m.group(1)


class _Ctx:
    """Per-file values shared by every Document produced from that file."""

    def __init__(self, path: Path, practice_area: str | None, now: datetime | None, loader: str) -> None:
        self.path = path
        self.doc_id = make_doc_id(path)
        self.practice_area = practice_area or infer_practice_area(path)
        self.timestamp = (now or datetime.now(timezone.utc)).isoformat()
        self.file_hash = sha256_bytes(path.read_bytes())
        self.loader = loader

    def doc(self, text: str, *, page: int | None, section: str | None, sections: list[str],
            extra: dict[str, Any] | None = None) -> Document:
        meta: dict[str, Any] = {
            "doc_id": self.doc_id, "filename": self.path.name, "source": str(self.path),
            "doc_type": self.path.suffix.lstrip(".").lower(), "loader": self.loader,
            "page": page, "section": section, "sections": sections,
            "practice_area": self.practice_area, "ingest_timestamp": self.timestamp,
            "content_hash": sha256_text(text), "file_sha256": self.file_hash,
        }
        meta.update(extra or {})
        return Document(page_content=text, metadata=meta)


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip()).lower())


def strip_repeated_page_lines(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop running headers/footers: lines repeated in the first/last two lines of >= half
    of the pages (digits ignored, so 'Page 2 of 5' counts). The first occurrence is kept so
    no content (e.g. a document-level notice) is lost, and clauses spanning pages stay whole.
    """
    if len(pages) < 2:
        return pages
    zones: list[set[int]] = []
    for _, raw in pages:
        idx = [i for i, ln in enumerate(raw.splitlines()) if ln.strip()]
        zones.append(set(idx[:2] + idx[-2:]))
    per_page = [{_norm_line(ln) for i, ln in enumerate(raw.splitlines()) if i in z}
                for (_, raw), z in zip(pages, zones)]
    counts = Counter(n for page in per_page for n in page)
    threshold = max(2, math.ceil(len(pages) / 2))
    repeated = {n for n, c in counts.items() if c >= threshold}
    seen: set[str] = set()
    out: list[tuple[int, str]] = []
    for (no, raw), zone in zip(pages, zones):
        kept: list[str] = []
        for i, ln in enumerate(raw.splitlines()):
            n = _norm_line(ln)
            if i in zone and n in repeated:
                if n in seen:
                    continue
                seen.add(n)
            kept.append(ln)
        out.append((no, "\n".join(kept)))
    return out


def _paged_documents(pages: Iterable[tuple[int, str]], ctx: _Ctx) -> list[Document]:
    """Turn ``(page_no, raw_text)`` into Documents, carrying the section across pages."""
    docs: list[Document] = []
    carried: str | None = None
    for page_no, raw in strip_repeated_page_lines(list(pages)):
        text = reflow(raw)
        if not text.strip():
            log.warning("%s page %s has no extractable text (scanned?)", ctx.path.name, page_no)
            continue
        heads = find_headings(text)
        at_start = heads[0][1] if heads and heads[0][0] == 0 else carried
        docs.append(ctx.doc(text, page=page_no, section=at_start, sections=[h for _, h in heads]))
        if heads:
            carried = heads[-1][1]
    return docs


# ------------------------------------------------------------------- PDF
def _pdf_pages_unstructured(path: Path) -> list[tuple[int, str]]:
    """Extract pages with UnstructuredPDFLoader (elements mode). Raises on any failure."""
    cls = getattr(importlib.import_module("langchain_community.document_loaders"), "UnstructuredPDFLoader")
    elements = cls(str(path), mode="elements").load()
    by_page: dict[int, list[str]] = {}
    for el in elements:
        page = int(el.metadata.get("page_number") or 1)
        by_page.setdefault(page, []).append(el.page_content)
    if not by_page:
        raise ValueError("unstructured returned no elements")
    return [(p, "\n".join(parts)) for p, parts in sorted(by_page.items())]


def _pdf_pages_pypdf(path: Path) -> list[tuple[int, str]]:
    """Extract pages with PyPDF."""
    from pypdf import PdfReader

    return [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(str(path)).pages, start=1)]


def load_pdf(path: Path, practice_area: str | None = None, now: datetime | None = None,
             prefer_unstructured: bool = True) -> list[Document]:
    """Load a PDF as one Document per page (UnstructuredPDFLoader, PyPDF fallback)."""
    loader, pages = "pypdf", None
    if prefer_unstructured:
        try:
            pages, loader = _pdf_pages_unstructured(path), "unstructured"
        except Exception as exc:  # missing package, poppler/tesseract, parse error ...
            log.info("UnstructuredPDFLoader unavailable for %s (%s); using PyPDF", path.name, exc)
    if pages is None:
        pages = _pdf_pages_pypdf(path)
    return _paged_documents(pages, _Ctx(path, practice_area, now, loader))


# ------------------------------------------------------------------ DOCX
def _docx_text_python_docx(path: Path) -> str:
    """Extract text keeping heading paragraphs and table rows on their own lines."""
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = DocxDocument(str(path))
    lines: list[str] = []
    for child in d.element.body.iterchildren():
        if child.tag.endswith("}p"):
            p = Paragraph(child, d)
            if p.text.strip():
                lines.append(p.text.strip())
                lines.append("")  # blank line: keeps paragraphs apart in reflow()
        elif child.tag.endswith("}tbl"):
            for row in Table(child, d).rows:
                lines.append(" | ".join(c.text.strip() for c in row.cells))
            lines.append("")
    return "\n".join(lines)


def _docx_text_docx2txt(path: Path) -> str:
    cls = getattr(importlib.import_module("langchain_community.document_loaders"), "Docx2txtLoader")
    return "\n".join(d.page_content for d in cls(str(path)).load())


def load_docx(path: Path, practice_area: str | None = None, now: datetime | None = None) -> list[Document]:
    """Load a DOCX as a single Document (``page=None``: DOCX has no fixed pagination)."""
    loader = "python-docx"
    try:
        raw = _docx_text_python_docx(path)
    except ImportError:
        raw, loader = _docx_text_docx2txt(path), "docx2txt"
    ctx = _Ctx(path, practice_area, now, loader)
    text = reflow(raw)
    heads = find_headings(text)
    at_start = heads[0][1] if heads and heads[0][0] == 0 else None
    return [ctx.doc(text, page=None, section=at_start, sections=[h for _, h in heads])]


# ------------------------------------------------------------- JSON / CSV
def _record_to_document(rec: dict[str, Any], index: int, ctx: _Ctx, extra: dict[str, Any]) -> Document:
    label = next((str(rec[k]) for k in _LABEL_KEYS if rec.get(k) not in (None, "")), f"row-{index + 1}")
    desc = rec.get("description")
    head = f"{label} - {desc}" if desc else label
    body = "; ".join(f"{k}: {v}" for k, v in rec.items()
                     if v not in (None, "") and k not in (*_LABEL_KEYS, "description"))
    text = f"{head}\n{body}" if body else head
    return ctx.doc(text, page=None, section=label, sections=[label], extra={"row_index": index, **extra})


def _records_from_json(data: Any) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    """Find the list of record dicts in a JSON payload; also return top-level scalar notes."""
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        return data, {}
    if isinstance(data, dict):
        notes = {k: v for k, v in data.items() if isinstance(v, (str, int, float)) and k in ("notice", "title")}
        for key in (*_RECORD_KEYS, *data):
            val = data.get(key)
            if isinstance(val, list) and val and all(isinstance(r, dict) for r in val):
                return val, notes
    return None, {}


def load_json(path: Path, practice_area: str | None = None, now: datetime | None = None) -> list[Document]:
    """Load JSON: one Document per record when it contains a list of objects, else one Document."""
    ctx = _Ctx(path, practice_area, now, "json")
    data = json.loads(path.read_text(encoding="utf-8"))
    records, notes = _records_from_json(data)
    if records is None:
        text = json.dumps(data, indent=2, ensure_ascii=False)
        return [ctx.doc(text, page=None, section=None, sections=[])]
    return [_record_to_document(r, i, ctx, notes) for i, r in enumerate(records)]


def load_csv(path: Path, practice_area: str | None = None, now: datetime | None = None) -> list[Document]:
    """Load a CSV with a header row: one Document per row."""
    ctx = _Ctx(path, practice_area, now, "csv")
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    return [_record_to_document(r, i, ctx, {}) for i, r in enumerate(rows)]


# ------------------------------------------------------------------ API
_LOADERS: dict[str, Callable[..., list[Document]]] = {
    ".pdf": load_pdf, ".docx": load_docx, ".json": load_json, ".csv": load_csv,
}


def load_file(path: Path | str, practice_area: str | None = None, now: datetime | None = None,
              **kwargs: Any) -> list[Document]:
    """Load one file by extension into provenance-tagged Documents.

    Raises:
        ValueError: Unsupported extension.
    """
    p = Path(path)
    loader = _LOADERS.get(p.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type {p.suffix!r}; supported: {sorted(SUPPORTED_SUFFIXES)}")
    if loader is not load_pdf:
        kwargs = {}  # PDF-only options (e.g. prefer_unstructured)
    return loader(p, practice_area=practice_area, now=now, **kwargs)


def load_directory(directory: Path | str, practice_area: str | None = None, pattern: str = "*",
                   now: datetime | None = None, **kwargs: Any) -> list[Document]:
    """Load every supported file in ``directory`` (non-recursive), sorted by name.

    Files that fail to load are logged and skipped so one bad file cannot stop a batch.
    """
    docs: list[Document] = []
    for p in sorted(Path(directory).glob(pattern)):
        if p.suffix.lower() not in SUPPORTED_SUFFIXES or not p.is_file():
            continue
        try:
            docs.extend(load_file(p, practice_area=practice_area, now=now, **kwargs))
        except Exception:
            log.exception("Failed to ingest %s", p)
    return docs
