"""Shared regexes/helpers for legal-document structure (headings, sub-clauses).

Headings recognised (one per line):
  ``Section 143A - Title``, ``Clause 9.2: Title``, ``Rule 48A`` (label only),
  ``Finding F-1 - Title``, and dotted numbering such as ``9.2 Tax indemnity``.
A line that merely *starts* with ``Section 143A of the ...`` is body text, not a heading.
"""

from __future__ import annotations

import re

HEADING_WORDS = (
    r"(?:Section|Rule|Clause|Article|Para(?:graph)?|Regulation|Schedule|Chapter|Part|"
    r"Finding|Note|Recommendation)"
)
_SEP = r"[-–—:]"
# Body of a heading line (no anchors) so it can be reused inside lookaheads.
HEADING_BODY = (
    rf"(?:{HEADING_WORDS}\s+[A-Za-z0-9][\w()/\-]*(?:\.[\w()/\-]+)*\s*(?:{_SEP}\s*[^\n]*)?"
    r"|\d+(?:\.\d+)+\.?\s+[A-Z][^.\n]{0,80})"
)
HEADING_LINE_RE = re.compile(rf"^(?P<line>{HEADING_BODY})$", re.MULTILINE)
SUBCLAUSE_START_RE = re.compile(r"^(?:\([a-zA-Z0-9]{1,4}\)|\d{1,2}\.)\s+\S")
_LABEL_RE = re.compile(rf"^({HEADING_WORDS}\s+[A-Za-z0-9][\w()/\-]*(?:\.[\w()/\-]+)*|\d+(?:\.\d+)+)")


def is_heading(line: str) -> bool:
    """Return True if ``line`` (already stripped) is a legal heading line."""
    return bool(line) and len(line) <= 160 and HEADING_LINE_RE.fullmatch(line) is not None


def heading_label(line: str) -> str:
    """Return the clause label of a heading line (``'Clause 9.2'``), or the line itself."""
    m = _LABEL_RE.match(line.strip())
    return m.group(1).strip() if m else line.strip()


def find_headings(text: str) -> list[tuple[int, str]]:
    """Return ``(char_offset, label)`` for every heading line in ``text``."""
    return [(m.start(), heading_label(m.group("line"))) for m in HEADING_LINE_RE.finditer(text)]


def reflow(text: str) -> str:
    """Join hard-wrapped lines into paragraphs; keep headings and sub-clauses on own lines.

    Output uses ``\\n\\n`` before each heading and ``\\n`` between other blocks, so clause
    boundaries are unambiguous for the splitter.
    """
    blocks: list[tuple[str, bool]] = []  # (text, is_heading)
    cur: list[str] = []

    def flush() -> None:
        if cur:
            blocks.append((" ".join(cur), False))
            cur.clear()

    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            flush()
        elif is_heading(line):
            flush()
            blocks.append((line, True))
        elif SUBCLAUSE_START_RE.match(line):
            flush()
            cur.append(line)
        else:
            cur.append(line)
    flush()

    out: list[str] = []
    for i, (blk, head) in enumerate(blocks):
        if i:
            out.append("\n\n" if head else "\n")
        out.append(blk)
    return "".join(out)


# Separators for RecursiveCharacterTextSplitter(is_separator_regex=True), coarse -> fine.
CLAUSE_SEPARATORS: list[str] = [
    rf"\n+(?=(?m:{HEADING_BODY}$))",  # clause/section/rule/article heading
    r"\n(?=\([a-zA-Z0-9]{1,4}\)\s)",  # (a) (i) sub-clauses
    r"\n(?=\d{1,2}\.\s)",  # 1. 2. numbered items
    r"\n\n",
    r"\n",
    r"(?<=[.;:])\s+",  # sentence / clause-item boundary
    r" ",
    "",
]
