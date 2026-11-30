"""Request models for the API (responses are plain JSON built by the services)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PracticeArea = Literal["tax", "grc", "deal"]
EngineChoice = Literal["standard", "hyde", "graph", "all"]


class ChatRequest(BaseModel):
    """POST /chat body."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    practice_area: PracticeArea = "tax"
    engine: EngineChoice = "graph"
    hyperparams: dict[str, int] | None = Field(None, description="partial override of chunk_size.. rrf_alpha")
    top_k: int | None = Field(None, ge=1, le=50)
    rerank_top_n: int | None = Field(None, ge=1, le=20)
    rerank_mode: Literal["cross_encoder", "llm", "none"] | None = None
    max_iterations: int | None = Field(None, ge=0, le=5)
    enabled_nodes: dict[str, bool] | None = None
    enabled_edges: dict[str, bool] | None = None
    area_filter: list[PracticeArea] | None = None
    doc_filter: list[str] | None = None
    use_selection: bool = Field(True, description="apply the KG canvas selection set via POST /graph/selection")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class SelectionRequest(BaseModel):
    """POST /graph/selection body."""

    model_config = ConfigDict(extra="forbid")

    node_ids: list[str] = Field(default_factory=list, max_length=5000)
    edge_ids: list[str] = Field(default_factory=list, max_length=20000)
    apply_to_retrieval: bool = True


class ToggleRequest(BaseModel):
    """POST /workflow/toggle body: exactly one of node / edge / reset."""

    model_config = ConfigDict(extra="forbid")

    node: str | None = None
    edge: str | None = None
    enabled: bool = True
    reset: bool = False


class HyperparamsUpdate(BaseModel):
    """PUT /hyperparams body (any subset)."""

    model_config = ConfigDict(extra="forbid")

    chunk_size: int | None = None
    chunk_overlap: int | None = None
    hyde_n: int | None = None
    graph_hops_k: int | None = None
    rrf_alpha: int | None = None
    top_k: int | None = None
    rerank_top_n: int | None = None
    rerank_mode: Literal["cross_encoder", "llm", "none"] | None = None
    max_iterations: int | None = None
    min_evidence_chunks: int | None = None


class BenchmarkRequest(BaseModel):
    """POST /benchmark/run body."""

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = Field(None, max_length=80)
    limit: int | None = Field(None, ge=1, le=1000, description="stratified sample of N questions (after the filters below)")
    practice_areas: list[PracticeArea] | None = Field(None, description="only questions of these practice areas")
    question_types: list[Literal["simple_keyword", "multi_hop", "vocab_mismatch"]] | None = Field(None, description="only these question types")
    qids: list[str] | None = Field(None, max_length=200, description="only these gold question ids")
    engines: list[Literal["standard", "hyde", "graph"]] = Field(default_factory=lambda: ["standard", "hyde", "graph"])
    concurrency: int = Field(1, ge=1, le=8)
    warmup: int = Field(1, ge=0, le=5)
    rerank_mode: Literal["cross_encoder", "llm", "none"] | None = None


class CompareRequest(BaseModel):
    """POST /workflow/compare body: the same question under the CURRENT toggles and with everything switched on."""

    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(None, min_length=1, max_length=4000)
    qid: str | None = Field(None, max_length=80, description="a gold question id: adds recall / entity-relation KPIs")
    engine: Literal["standard", "hyde", "graph"] = "graph"
    practice_area: PracticeArea = "tax"
    score: bool = Field(False, description="also score faithfulness with the judge (extra LLM calls)")

    @model_validator(mode="after")
    def _query_or_qid(self) -> "CompareRequest":
        if not (self.query and self.query.strip()) and not self.qid:
            raise ValueError("send a query or a gold question id (qid)")
        return self


class GuardrailArea(BaseModel):
    """One practice area's guardrail rules, as injected into the system prompt."""

    id: PracticeArea
    name: str
    rules: list[str]


class GuardrailsResponse(BaseModel):
    """GET /guardrails body."""

    areas: list[GuardrailArea]


class ChunkDetail(BaseModel):
    """GET /chunks/{chunk_id} body: the full source chunk behind a citation."""

    chunk_id: str
    doc_id: str
    filename: str | None = None
    doc_type: str | None = None
    page: int | None = None
    section: str | None = None
    sections: list[str] = Field(default_factory=list, description="every section heading that starts inside the chunk")
    practice_area: str | None = None
    token_count: int | None = None
    ingested_at: str | None = None
    text: str


class ChunkRef(BaseModel):
    """A chunk that evidences an entity or relation (snippet only; full text via GET /chunks/{id})."""

    chunk_id: str
    doc_id: str
    filename: str | None = None
    page: int | None = None
    section: str | None = None
    practice_area: str | None = None
    snippet: str


class EntityRef(BaseModel):
    id: str
    label: str
    type: str


class NodeRelation(BaseModel):
    """One relation of an entity, seen from that entity."""

    edge_id: str
    direction: Literal["out", "in"]
    predicate: str
    confidence: float
    other: EntityRef


class NodeDetail(BaseModel):
    """GET /graph/nodes/{id}."""

    id: str
    label: str
    type: str
    aliases: list[str]
    degree: int
    doc_ids: list[str]
    practice_areas: list[str]
    relations: list[NodeRelation]
    evidence: list[ChunkRef]
    evidence_total: int


class EdgeDetail(BaseModel):
    """GET /graph/edges/{id}."""

    id: str
    source: EntityRef
    target: EntityRef
    predicate: str
    confidence: float
    evidence: list[ChunkRef]
    evidence_total: int


def dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(exclude_none=True)
