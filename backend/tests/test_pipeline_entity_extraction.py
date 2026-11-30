"""Tests for app.pipeline.entity_extraction (fake LLM, no network)."""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app.pipeline.entity_extraction import (
    ChunkExtraction, Entity, EntityRelationExtractor, ExtractionError, ExtractionResult, Relation,
    PROMPT_VERSION, RELATION_VOCAB, dump_extractions,
)

TEXT = ("Circular SYN-CBDT-07/2025 is issued by the Central Board of Direct Taxes (CBDT). "
        "Section 143A of the SITA is amended; failure to deduct tax attracts a penalty under Section 270B.")


class FakeLLM:
    """Scripted chat model: each invoke pops the next response (exceptions are raised)."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses, self.calls = list(responses), []

    def with_structured_output(self, schema: type) -> "FakeLLM":
        assert schema is ExtractionResult
        return self

    def invoke(self, messages: list[Any]) -> Any:
        self.calls.append(messages)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


GOOD = ExtractionResult(
    entities=[Entity(name="Central Board of Direct Taxes", type="Authority", aliases=["CBDT"]),
              Entity(name="Circular SYN-CBDT-07/2025", type="Circular"),
              Entity(name="Section 143A", type="Statute/Section", aliases=["SITA"]),
              Entity(name="Section 270B", type="Statute/Section")],
    relations=[Relation(source="CBDT", relation="issues", target="Circular SYN-CBDT-07/2025", evidence_chunk_id="WRONG"),
               Relation(source="Circular SYN-CBDT-07/2025", relation="AMENDS", target="Section 143A")],
)


def chunk(text: str = TEXT, cid: str = "doc#p1-0-abc") -> Document:
    return Document(page_content=text, metadata={"chunk_id": cid})


def make(llm: FakeLLM, tmp_path: Path | None = None, **kw: Any) -> EntityRelationExtractor:
    kw.setdefault("sleep", lambda s: None)
    return EntityRelationExtractor(llm, cache_dir=tmp_path, model_name="m1", **kw)


# ----------------------------------------------------------------- schemas
def test_schema_fields_and_type_coercion() -> None:
    e = Entity(name=" Section 5 ", type="Section")  # synonym -> canonical type
    assert e.name == "Section 5" and e.type == "Statute/Section" and e.aliases == []
    assert Relation(source="a", relation="refers to", target="b").relation == "REFERS_TO"
    assert Relation(source="a", relation="X", target="b").evidence_chunk_id == ""
    with pytest.raises(ValidationError):
        Entity(name="x", type="Banana")
    with pytest.raises(ValidationError):
        Entity(name="", type="Party")


def test_all_spec_entity_types_accepted() -> None:
    for t in ["Authority", "Statute/Section", "Circular", "Obligation", "Penalty", "Party", "Clause", "Threshold"]:
        assert Entity(name="x", type=t).type == t


# --------------------------------------------------------------- extraction
def test_extracts_validates_and_stamps_evidence_chunk_id() -> None:
    out = make(FakeLLM([GOOD])).extract_chunk(chunk())
    assert out.error is None and not out.from_cache and out.chunk_id == "doc#p1-0-abc"
    assert {e.name for e in out.entities} == {"Central Board of Direct Taxes", "Circular SYN-CBDT-07/2025",
                                              "Section 143A", "Section 270B"}
    rels = {(r.source, r.relation, r.target) for r in out.relations}
    # alias endpoint 'CBDT' is mapped to the entity name; relation type upper-cased
    assert ("Central Board of Direct Taxes", "ISSUES", "Circular SYN-CBDT-07/2025") in rels
    assert all(r.evidence_chunk_id == "doc#p1-0-abc" for r in out.relations)  # LLM's 'WRONG' overridden


def test_prompt_contains_schema_vocabulary_and_chunk() -> None:
    llm = FakeLLM([GOOD])
    make(llm).extract_chunk(chunk())
    system, human = llm.calls[0]
    for rel in RELATION_VOCAB:
        assert rel in system.content
    for t in ("Authority", "Statute/Section", "Circular", "Obligation", "Penalty", "Party", "Clause", "Threshold"):
        assert t in system.content
    assert TEXT in human.content


def test_ungrounded_entities_and_bad_relations_are_dropped() -> None:
    bad = ExtractionResult(
        entities=[Entity(name="Central Board of Direct Taxes", type="Authority"),
                  Entity(name="Ministry of Finance", type="Authority"),  # not in text
                  Entity(name="Section 270B", type="Statute/Section")],
        relations=[Relation(source="Central Board of Direct Taxes", relation="LOVES", target="Section 270B"),
                   Relation(source="Central Board of Direct Taxes", relation="REFERS_TO", target="Ministry of Finance"),
                   Relation(source="Section 270B", relation="REFERS_TO", target="Section 270B"),
                   Relation(source="Central Board of Direct Taxes", relation="REFERS_TO", target="Section 270B")])
    out = make(FakeLLM([bad])).extract_chunk(chunk())
    assert {e.name for e in out.entities} == {"Central Board of Direct Taxes", "Section 270B"}
    assert [(r.source, r.relation, r.target) for r in out.relations] == [
        ("Central Board of Direct Taxes", "REFERS_TO", "Section 270B")]
    joined = " | ".join(out.warnings)
    assert "ungrounded" in joined and "unknown type" in joined and "bad endpoints" in joined


def test_grounding_can_be_disabled() -> None:
    r = ExtractionResult(entities=[Entity(name="Ministry of Finance", type="Authority")])
    out = make(FakeLLM([r]), require_grounding=False).extract_chunk(chunk())
    assert [e.name for e in out.entities] == ["Ministry of Finance"]


def test_duplicate_entities_merged_with_aliases() -> None:
    r = ExtractionResult(entities=[Entity(name="Section 143A", type="Statute/Section", aliases=["SITA"]),
                                   Entity(name="section 143a", type="Statute/Section", aliases=["Section 143A of the SITA"])])
    out = make(FakeLLM([r])).extract_chunk(chunk())
    assert len(out.entities) == 1 and out.entities[0].aliases == ["SITA", "Section 143A of the SITA"]


def test_accepts_dict_output() -> None:
    raw = {"entities": [{"name": "Section 270B", "type": "Statute/Section"}], "relations": []}
    assert make(FakeLLM([raw])).extract_chunk(chunk()).entities[0].name == "Section 270B"


# ------------------------------------------------------------- retry logic
def test_retries_after_validation_error_and_feeds_error_back() -> None:
    llm = FakeLLM([{"entities": [{"name": "x", "type": "Banana"}]}, GOOD])
    sleeps: list[float] = []
    ex = EntityRelationExtractor(llm, model_name="m", backoff_s=0.5, sleep=sleeps.append)
    out = ex.extract_chunk(chunk())
    assert out.error is None and len(out.entities) == 4
    assert ex.stats["llm_calls"] == 2 and ex.stats["retries"] == 1 and sleeps == [0.5]
    assert "previous answer was invalid" in llm.calls[1][1].content and "ValidationError" in llm.calls[1][1].content


def test_retries_on_transport_error_and_none_output() -> None:
    llm = FakeLLM([RuntimeError("timeout"), None, GOOD])
    out = make(llm, max_retries=2).extract_chunk(chunk())
    assert out.error is None and len(llm.calls) == 3


def test_gives_up_after_max_retries_and_does_not_cache(tmp_path: Path) -> None:
    llm = FakeLLM([RuntimeError("boom")] * 3)
    ex = make(llm, tmp_path, max_retries=2)
    out = ex.extract_chunk(chunk())
    assert out.error and "3 attempts" in out.error and out.entities == []
    assert ex.stats["failures"] == 1 and list(tmp_path.glob("*.json")) == []
    with pytest.raises(ExtractionError):
        make(FakeLLM([RuntimeError("x")]), max_retries=0).extract_text("text")


# ------------------------------------------------------------------- cache
def test_disk_cache_hit_skips_llm_and_restamps_chunk_id(tmp_path: Path) -> None:
    llm = FakeLLM([GOOD])
    ex = make(llm, tmp_path)
    first = ex.extract_chunk(chunk(cid="A"))
    second = ex.extract_chunk(chunk(cid="B"))  # same text, different chunk
    assert len(llm.calls) == 1 and ex.stats["cache_hits"] == 1
    assert second.from_cache and not first.from_cache
    assert {r.evidence_chunk_id for r in second.relations} == {"B"}
    assert [e.name for e in second.entities] == [e.name for e in first.entities]
    # a fresh extractor instance (new process) reuses the file
    llm2 = FakeLLM([])
    assert make(llm2, tmp_path).extract_chunk(chunk(cid="C")).from_cache and llm2.calls == []


def test_cache_key_depends_on_text_model_and_prompt_version(tmp_path: Path) -> None:
    a = EntityRelationExtractor(FakeLLM([]), cache_dir=tmp_path, model_name="m1")
    b = EntityRelationExtractor(FakeLLM([]), cache_dir=tmp_path, model_name="m2")
    assert a.cache_key("t") == a.cache_key("t") and a.cache_key("t") != a.cache_key("u") != b.cache_key("t")
    assert PROMPT_VERSION == "v1"


def test_corrupt_cache_entry_is_ignored(tmp_path: Path) -> None:
    llm = FakeLLM([GOOD])
    ex = make(llm, tmp_path)
    (tmp_path / f"{ex.cache_key(TEXT)}.json").write_text("{not json")
    assert not ex.extract_chunk(chunk()).from_cache and len(llm.calls) == 1


def test_extract_chunks_reports_partial_failures_and_dump(tmp_path: Path) -> None:
    llm = FakeLLM([GOOD, RuntimeError("x")])
    outs = make(llm, max_retries=0).extract_chunks([chunk(cid="ok"), chunk("Other text about Section 270B.", cid="bad")])
    assert [o.error is None for o in outs] == [True, False]
    dump_extractions(outs, tmp_path / "out.json")
    loaded = json.loads((tmp_path / "out.json").read_text())
    assert loaded[1]["error"] and ChunkExtraction.model_validate(loaded[0]).chunk_id == "ok"


def test_chunk_without_id_gets_hash_id() -> None:
    out = make(FakeLLM([GOOD])).extract_chunk(Document(page_content=TEXT, metadata={}))
    assert len(out.chunk_id) == 12
