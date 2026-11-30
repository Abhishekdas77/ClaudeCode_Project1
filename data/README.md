# data/

| Folder | Purpose | Git |
|---|---|---|
| `raw/` | Source documents to ingest (PDF, DOCX, JSON, CSV) | Ignored, except the `SAMPLE_*` files |
| `processed/` | Generated indexes (Chroma, BM25, graph, SQLite) | Ignored |
| `eval/` | Gold evaluation sets | Tracked |

## SYNTHETIC SAMPLE corpus

Every `raw/SAMPLE_*` file is **SYNTHETIC SAMPLE – for benchmarking only**, and the label appears in each file's header. The statutes, sections, circular numbers, rates, parties and amounts are invented. Names such as SITA, SKMD, SPMLA, SCA and SFEMA mark fictional laws. Real authority names (CBDT, RBI, FIU) appear only so that synonym handling can be tested. Do not rely on any of it as legal, tax or regulatory guidance.

| Practice area | Files |
|---|---|
| Tax | `SAMPLE_tax_gst_einvoicing_circular.pdf`, `SAMPLE_tax_cbdt_circular_tds.pdf`, `SAMPLE_tax_sita_extracts.docx`, `SAMPLE_tax_rate_table.json` |
| GRC | `SAMPLE_grc_kyc_master_direction.pdf`, `SAMPLE_grc_spmla_extracts.pdf`, `SAMPLE_grc_internal_audit_sop.docx`, `SAMPLE_grc_third_party_risk_circular.pdf` |
| Deals | `SAMPLE_deal_mock_spa.pdf`, `SAMPLE_deal_companies_act_notes.docx`, `SAMPLE_deal_fema_notes.pdf`, `SAMPLE_deal_due_diligence_memo.docx` |

Built-in test cases:
- **Cross-document chain:** CBDT → Circular SYN-CBDT-07/2025 → amends SITA Section 143A → referenced in SPA Clauses 9.2 and 11.3 → quantified in the due diligence memo. A second chain links GRC controls (IA-KYC-xx) to SKMD paragraphs and to SPMLA/SKMD penalties. A third links FEMA notes to the SKMD KYC paragraphs.
- **Synonyms:** CBDT = Income Tax Department = Income Tax Dept = Tax Authority = the Board; RBI = the Regulator; FIU = Director, FIU. Aliases are listed in `eval/gold.json` under `entities`.
- **Prospective vs retrospective:** the Section 143A rate cut is prospective; the Section 92Q clarification is retrospective.

The files are generated, deterministically, from `scripts/sample_corpus/`. To regenerate them and `eval/gold.json`, run `python3 scripts/generate_sample_corpus.py`.

## Gold set (`eval/gold.json`)

It holds 36 questions, 12 per practice area (`tax`, `grc`, `deal`), 4 of each type:
- `simple_keyword`: wording matches the source.
- `multi_hop`: needs 2 or more documents or sections.
- `vocab_mismatch`: uses a synonym or paraphrase rather than the source terms.

Each question has `ground_truth_answer`, `facts[]` (`fact`, `doc`, `section`, `evidence_quote`) and `gold_triples[]` (`source`, `predicate`, `target`, using entity ids and the `predicate_vocabulary`). The top level also holds `entities` (with aliases) and `surface_links` for entity-resolution scoring. Facts map to the architecture's evidence units `(doc, section)`.

`backend/tests/test_sample_corpus.py` checks that every `evidence_quote` appears verbatim in the stated section and in the generated file. These items are marked `status: "approved"` and `provenance: "synthetic-author"`, meaning they were written alongside the documents and are not human-reviewed real-world gold.

## Using real documents

1. Drop your PDF/DOCX/JSON/CSV files into `data/raw/`. Anything not named `SAMPLE_*` is git-ignored, so confidential files will not be committed.
2. Ingest them from the UI (Tab 1) or the ingest API.
3. Build a gold set for your corpus: copy the structure of `eval/gold.json` into a new file, e.g. `eval/my_gold.json`. Use the same `facts[]` and `gold_triples[]` shape, and keep real-document gold files out of git if the documents are confidential. The drafting tool planned in ARCHITECTURE.md (step 7a) will generate unreviewed candidates for you to approve.
4. Benchmark results are only meaningful against a gold set that matches the ingested corpus. Do not score real documents against the sample gold set.
