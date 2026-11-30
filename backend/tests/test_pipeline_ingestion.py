"""Tests for app.pipeline.ingestion."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.pipeline import ingestion
from app.pipeline.ingestion import (
    infer_practice_area, load_csv, load_directory, load_file, strip_repeated_page_lines,
)

REQUIRED = {"doc_id", "filename", "page", "section", "practice_area", "ingest_timestamp", "content_hash"}
AREA = {"tax": "tax", "grc": "grc", "deal": "deal"}
FIXED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def sample_files(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.glob("SAMPLE_*"))


def test_all_sample_files_load_with_full_provenance(raw_dir: Path) -> None:
    files = sample_files(raw_dir)
    assert len(files) == 12
    for f in files:
        docs = load_file(f, now=FIXED)
        assert docs, f.name
        for d in docs:
            assert REQUIRED <= set(d.metadata), f.name
            assert d.metadata["filename"] == f.name
            assert d.metadata["doc_id"] == f.stem
            assert d.metadata["practice_area"] == AREA[f.stem.split("_")[1]]
            assert d.metadata["ingest_timestamp"] == FIXED.isoformat()
            assert d.metadata["content_hash"] == hashlib.sha256(d.page_content.encode()).hexdigest()
            assert d.metadata["file_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()


def test_infer_practice_area_and_override(raw_dir: Path, tmp_path: Path) -> None:
    assert infer_practice_area(Path("x_deals_y.pdf")) == "deal"
    assert infer_practice_area(Path("random.pdf")) == "unspecified"
    docs = load_file(raw_dir / "SAMPLE_tax_rate_table.json", practice_area="grc")
    assert {d.metadata["practice_area"] for d in docs} == {"grc"}


def test_pdf_pages_sections_and_carry_over(raw_dir: Path) -> None:
    docs = load_file(raw_dir / "SAMPLE_deal_mock_spa.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert docs[0].metadata["sections"][:2] == ["Clause 1.1", "Clause 2.1"]
    # page 2 starts in the middle of Clause 11.3 -> carried from page 1
    assert docs[1].metadata["section"] == "Clause 11.3"
    assert docs[1].metadata["sections"] == ["Clause 12.2", "Clause 14"]
    # false positive guard: 'Schedule 3.' at a wrapped line start is not a heading
    assert "Schedule 3." not in docs[0].metadata["sections"]


def test_pdf_uses_pypdf_fallback_when_unstructured_missing(raw_dir: Path) -> None:
    docs = load_file(raw_dir / "SAMPLE_tax_cbdt_circular_tds.pdf")  # langchain_community absent / fails
    assert {d.metadata["loader"] for d in docs} <= {"pypdf", "unstructured"}
    forced = load_file(raw_dir / "SAMPLE_tax_cbdt_circular_tds.pdf", prefer_unstructured=False)
    assert {d.metadata["loader"] for d in forced} == {"pypdf"}


def test_pdf_prefers_unstructured_then_falls_back(raw_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = raw_dir / "SAMPLE_tax_gst_einvoicing_circular.pdf"
    monkeypatch.setattr(ingestion, "_pdf_pages_unstructured", lambda p: [(1, "Para 1 - Test\nHello world.")])
    docs = load_file(path)
    assert docs[0].metadata["loader"] == "unstructured" and docs[0].metadata["section"] == "Para 1"

    def boom(_: Path):
        raise OSError("poppler not installed")

    monkeypatch.setattr(ingestion, "_pdf_pages_unstructured", boom)
    assert load_file(path)[0].metadata["loader"] == "pypdf"


def test_repeated_running_headers_removed_but_kept_once(raw_dir: Path) -> None:
    docs = load_file(raw_dir / "SAMPLE_deal_mock_spa.pdf")
    joined = " ".join(d.page_content for d in docs)
    assert joined.count("SYNTHETIC SAMPLE") == 1
    assert docs[1].page_content.startswith("market changes are excluded.")


def test_strip_repeated_page_lines_ignores_page_numbers() -> None:
    pages = [(1, "ACME Ltd\nBody one\nPage 1 of 3"), (2, "ACME Ltd\nBody two\nPage 2 of 3"),
             (3, "ACME Ltd\nBody three\nPage 3 of 3")]
    out = [t for _, t in strip_repeated_page_lines(pages)]
    assert out[0].splitlines() == ["ACME Ltd", "Body one", "Page 1 of 3"]
    assert out[1].splitlines() == ["Body two"] and out[2].splitlines() == ["Body three"]
    assert strip_repeated_page_lines(pages[:1]) == pages[:1]


def test_empty_pages_skipped(monkeypatch: pytest.MonkeyPatch, raw_dir: Path) -> None:
    monkeypatch.setattr(ingestion, "_pdf_pages_pypdf", lambda p: [(1, "   "), (2, "Para 1 - A\nText.")])
    docs = load_file(raw_dir / "SAMPLE_tax_gst_einvoicing_circular.pdf", prefer_unstructured=False)
    assert [d.metadata["page"] for d in docs] == [2]


def test_docx_headings_and_no_page(raw_dir: Path) -> None:
    (doc,) = load_file(raw_dir / "SAMPLE_grc_internal_audit_sop.docx")
    assert doc.metadata["page"] is None and doc.metadata["loader"] == "python-docx"
    assert doc.metadata["sections"] == ["Section 1", "Section 3.1", "Section 3.2", "Section 3.3",
                                         "Section 3.4", "Section 5", "Section 6", "Section 7"]
    assert "Control IA-KYC-06" in doc.page_content


def test_json_rows_become_documents(raw_dir: Path) -> None:
    docs = load_file(raw_dir / "SAMPLE_tax_rate_table.json")
    assert len(docs) == 10
    rt2 = next(d for d in docs if d.metadata["section"] == "RT-02")
    assert "revised rate" in rt2.page_content and "rate_percent: 1.0" in rt2.page_content
    assert "SYNTHETIC SAMPLE" in rt2.metadata["notice"] and rt2.metadata["row_index"] == 1


def test_json_without_records_is_single_document(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"a": 1}))
    (doc,) = load_file(p)
    assert '"a": 1' in doc.page_content and doc.metadata["practice_area"] == "unspecified"


def test_csv_rows(tmp_path: Path) -> None:
    p = tmp_path / "rates_tax.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerows([["id", "description", "rate"], ["R1", "Alpha rate", "5"], ["R2", "Beta rate", ""]])
    docs = load_csv(p)
    assert [d.metadata["section"] for d in docs] == ["R1", "R2"]
    assert docs[0].page_content == "R1 - Alpha rate\nrate: 5" and docs[1].page_content == "R2 - Beta rate"
    assert docs[0].metadata["practice_area"] == "tax"


def test_unsupported_extension_and_directory_loading(raw_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(tmp_path / "a.txt")
    (tmp_path / "notes.txt").write_text("ignore me")
    (tmp_path / "broken.json").write_text("{not json")
    docs = load_directory(raw_dir, pattern="SAMPLE_*")
    assert {d.metadata["doc_id"] for d in docs} == {p.stem for p in sample_files(raw_dir)}
    assert load_directory(tmp_path) == []  # broken file skipped, txt ignored
