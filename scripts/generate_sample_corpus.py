"""Generate the SYNTHETIC SAMPLE corpus (data/raw/SAMPLE_*) and data/eval/gold.json.

Usage (from the repo root):  python3 scripts/generate_sample_corpus.py
Output is deterministic. Requires reportlab and python-docx.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reportlab import rl_config  # noqa: E402

rl_config.invariant = 1  # deterministic PDF bytes

from docx import Document  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import getSampleStyleSheet  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer  # noqa: E402

from sample_corpus.content import ALL_DOCS, BANNER_DISPLAY, RATE_ROWS, Doc  # noqa: E402
from sample_corpus.gold import ENTITIES, PREDICATES, QUESTIONS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EVAL = ROOT / "data" / "eval"


def write_pdf(doc: Doc, path: Path) -> None:
    """Render a PDF with the banner in the page header and as the first line."""
    styles = getSampleStyleSheet()

    def header(canvas, _doc) -> None:  # noqa: ANN001
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(40, A4[1] - 28, BANNER_DISPLAY)
        canvas.restoreState()

    tpl = SimpleDocTemplate(str(path), pagesize=A4, title=doc.title, author="synthetic",
                            topMargin=50, leftMargin=40, rightMargin=40)
    flow = [Paragraph(f"<b>{escape(BANNER_DISPLAY)}</b>", styles["Normal"]), Spacer(1, 8),
            Paragraph(escape(doc.title), styles["Title"]),
            Paragraph(escape(doc.meta), styles["Italic"]), Spacer(1, 10)]
    for label, heading, body in doc.sections:
        flow.append(Paragraph(f"<b>{escape(label)} - {escape(heading)}</b>", styles["Heading3"]))
        flow.append(Paragraph(escape(body), styles["BodyText"]))
    tpl.build(flow, onFirstPage=header, onLaterPages=header)


def write_docx(doc: Doc, path: Path) -> None:
    """Render a DOCX with the banner in the section header and first paragraph."""
    d = Document()
    d.sections[0].header.paragraphs[0].text = BANNER_DISPLAY
    d.add_paragraph().add_run(BANNER_DISPLAY).bold = True
    d.add_heading(doc.title, level=1)
    d.add_paragraph(doc.meta).italic = True
    for label, heading, body in doc.sections:
        d.add_heading(f"{label} - {heading}", level=2)
        d.add_paragraph(body)
    d.core_properties.created = d.core_properties.modified = dt.datetime(2025, 12, 1)
    d.core_properties.author = "synthetic"
    d.save(str(path))


def write_json(doc: Doc, path: Path) -> None:
    """Write the rate table as JSON with an explicit notice field."""
    payload = {"notice": BANNER_DISPLAY, "title": doc.title, "description": doc.meta,
               "currency": "INR", "rows": RATE_ROWS}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_gold() -> dict:
    """Assemble gold.json content from the question definitions."""
    surface_links = [{"surface": a, "canonical": cid}
                     for cid, e in ENTITIES.items() for a in [e["name"], *e["aliases"]]]
    return {
        "schema_version": 1,
        "notice": BANNER_DISPLAY + ". Gold answers are only valid for the SAMPLE_* files in data/raw/.",
        "corpus": {d.doc_id: {"filename": d.filename, "practice_area": d.practice_area} for d in ALL_DOCS},
        "predicate_vocabulary": PREDICATES,
        "entities": ENTITIES,
        "surface_links": surface_links,
        "questions": QUESTIONS,
    }


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)
    writers = {"pdf": write_pdf, "docx": write_docx, "json": write_json}
    for doc in ALL_DOCS:
        writers[doc.kind](doc, RAW / doc.filename)
        print("wrote", RAW / doc.filename)
    gold_path = EVAL / "gold.json"
    gold_path.write_text(json.dumps(build_gold(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", gold_path, f"({len(QUESTIONS)} questions)")


if __name__ == "__main__":
    main()
