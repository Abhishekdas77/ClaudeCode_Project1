# ARCHITECTURE — multi-rag-benchmark

Design document (no application code yet). Spec of record: [CLAUDE.md](../CLAUDE.md). Status of work: [PROGRESS.md](../PROGRESS.md).

## 0. Decisions
1. **600 vs 512 tokens:** keep `chunk_size=600`. bge-large-en-v1.5 accepts 512 tokens, so each chunk is embedded as overlapping windows of ≤510 tokens, mean-pooled and L2-normalised into one 1024-dim vector. `embedding_windows` is stored per chunk.
2. **Reranker:** local cross-encoder `BAAI/bge-reranker-*` behind the `retrievers/rerank.py` interface (LLM rerank can be added later).
3. **Standard RAG** = dense-only top-k → rerank → synthesise. BM25 is used only by the Graph engine's hybrid search.
4. **Corpus exists, gold set does not.** An `evaluation/gold_draft.py` CLI drafts candidate Q&A, gold evidence units and surface-link/triple candidates from ingested chunks via LLM. Output goes to `data/eval/drafts/` as `status: "unreviewed"`. Only items a human marks `approved` are used by the benchmark runner. Reports always show gold-set size and % human-reviewed. The faithfulness-judge calibration set is labelled by a human from the same draft flow.

Still to confirm during implementation: corpus location/format and practice-area coverage; default LLM provider/model names for generator vs judge.

## 1. Backend module layout (`backend/app/`)
Each module ships with `backend/tests/test_<module>.py`. Dependencies point downward only: api → workflow → retrievers/generation → indexes/embeddings → schemas/config.

| Package | Files | Responsibility |
|---|---|---|
| `config/` | `settings.py`, `hyperparams.py` | pydantic-settings from `.env`; `Hyperparams` model (chunk_size=600, chunk_overlap=60, hyde_n=3, graph_hops_k=2, rrf_alpha=60) with validation ranges; overridable per request |
| `schemas/` | `provenance.py`, `chunk.py`, `graph.py`, `state.py`, `api.py`, `eval.py` | All pydantic v2 models; single source of truth for API and pipeline |
| `llm/` | `factory.py` | `get_chat_model(role)` → LangChain chat model by `LLM_PROVIDER`; roles `generator`, `extractor`, `judge`, `hyde` (judge may use a different model) |
| `ingestion/` | `loaders.py`, `provenance.py`, `pipeline.py`, `jobs.py` | Loader registry by extension (PDF→UnstructuredPDFLoader, DOCX→Docx2txt/Unstructured, JSON/CSV→tabular loaders emitting row-group Documents); sha256 dedupe; provenance attach; async job tracking |
| `chunking/` | `clause_segmenter.py`, `splitter.py` | Heading/regex legal clause segmenter (Section/Rule/Clause/Article/Schedule, (a)(i) nesting) → RecursiveCharacterTextSplitter (length fn = bge tokenizer) applied *only between* clauses; oversize clauses stay atomic |
| `extraction/` | `entity_relation.py`, `prompts.py`, `cache.py` | LLM structured-output extraction (controlled entity types + predicate vocabulary); cached by `sha256(chunk_text + prompt_version + model)` |
| `normalisation/` | `tokenizer.py`, `entity_normaliser.py`, `aliases.yaml` | bge HF tokenizer wrapper (token counts, 512 check); canonicalisation = alias table (CBDT = Income Tax Dept = Tax Authority) → regex for Section/Rule ids ("Sec. 194C" = "Section 194C") → embedding-similarity merge above a threshold (logged, never silent at low confidence) |
| `embeddings/` | `bge.py`, `node2vec.py` | bge-large-en-v1.5 (1024-dim, normalised, query instruction prefix on queries only, windowed for long chunks); Node2Vec over NetworkX with fixed seed |
| `indexes/` | `vector_store.py`, `bm25_index.py`, `graph/base.py`, `graph/networkx_store.py`, `registry.py` | Chroma (HNSW, cosine) wrapper; persisted BM25; `GraphStore` Protocol (`add_entities`, `add_relations`, `neighbors(ids, hops, filter)`, `subgraph(filter)`, `stats`) with NetworkX impl (Neo4j later); graph persisted as node-link JSON |
| `retrievers/` | `base.py`, `standard.py`, `hyde.py`, `graph.py`, `fusion.py` (RRF), `rerank.py` | `Retriever` protocol returning `list[Hit]`; hits carry `source` and score |
| `prompts/` | `costar.py`, `guardrails.py`, `templates.py` | One CO-STAR builder shared by all engines; guardrail text per practice area; template forces `[chunk_id]` citations + "Evidence gaps" section |
| `generation/` | `synthesis.py`, `citations.py` | Context block with chunk ids; post-validator rejects citations not in the retrieved set, flags uncited sentences, injects explicit gap disclosure when evidence is missing |
| `workflow/` | `builder.py`, `nodes/{expand,vector_search,bm25_search,graph_search,fuse,rerank,synthesize}.py`, `topology.py`, `events.py` | LangGraph assembly; topology built per request from enabled nodes/edges; emits node events for WS |
| `evaluation/` | `gold.py`, `gold_draft.py`, `recall.py`, `faithfulness.py`, `er_accuracy.py`, `latency.py`, `runner.py` | KPI computation and benchmark runner (§6) |
| `telemetry/` | `timers.py`, `store.py` | `perf_counter_ns` span context manager → `timings`; SQLite store for runs and benchmarks |
| `api/` | `main.py`, `routers/{ingest,chat,graph,workflow,config,telemetry,benchmark,ws}.py`, `deps.py` | FastAPI app, one router per tab, CORS for the Vite dev server |

Persistence (gitignored): `data/processed/{chroma/, bm25.pkl, graph.json, node2vec.npz, app.sqlite}`.

Engines share one workflow skeleton with different configuration:
- **standard:** expand = passthrough → dense top-k → (fuse skipped, single list) → rerank → synthesise
- **hyde:** expand = `hyde_n` hypothetical answers (LLM) → dense search per hypothesis + original query → RRF → rerank → synthesise
- **graph:** expand → dense + BM25 + graph traversal (entity linking → `graph_hops_k` hops) → RRF → rerank → synthesise

## 2. Shared LangGraph state
Pydantic v2 models for payloads; the LangGraph state is a `TypedDict` with `Annotated` reducers where parallel branches write (`timings` merged by dict-update, `events`/`errors` appended).

```python
class Hit(BaseModel):      chunk_id: str; score: float; source: Literal["vector","bm25","graph","hyde"]; rank: int; via_query: str|None; graph_path: list[str]|None
class Citation(BaseModel): citation_id: str; chunk_id: str; doc: str; page: int|None; section: str|None; quote: str|None
class Timings(BaseModel):  retrieval_ms: float; graph_ms: float; llm_ms: float; total_ms: float; spans: dict[str, float]

class RAGState(TypedDict, total=False):
    run_id: str
    query: str
    practice_area: Literal["tax","grc","deal"]
    engine: Literal["standard","hyde","graph"]
    hyperparams: Hyperparams                 # chunk_size.. rrf_alpha, plus top_k, rerank_top_n
    enabled_nodes: dict[str, bool]           # expand|vector|bm25|graph|fuse|rerank|synthesize
    enabled_edges: dict[str, bool]           # "expand->graph" etc.
    graph_filter: GraphFilter | None         # addition: Tab-2 scope
    doc_filter: list[str] | None             # addition: restrict to doc_ids
    expanded_queries: list[str]
    vector_hits: list[Hit]
    bm25_hits: list[Hit]
    graph_hits: list[Hit]
    fused: list[Hit]
    reranked: list[Hit]
    answer: str
    citations: list[Citation]
    gaps: list[str]                          # addition: explicit evidence-gap disclosures
    timings: Annotated[dict[str, float], merge_dict]
    events: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]
```
All fields requested in the brief are present. `run_id`, `graph_filter`, `doc_filter`, `gaps`, `events`, `errors` are additions needed for Tab 2/3 behaviour and traceability.

## 3. API contract
Base path `/api`; JSON; errors: `{"error": {"code", "message", "details"}}`. WebSocket messages use `{type, ts, payload}` envelopes.

**Tab 1 — Ingestion + chat**
- `POST /ingest` (multipart `files[]`, `practice_area_tags[]`) → `202 {job_id, documents:[{doc_id, filename, status}]}`
- `GET /ingest/jobs/{job_id}` → `{status, steps:[{name: loading|chunking|extraction|normalisation|embedding|indexing, done, total}], errors[]}`
- `WS /ws/ingest/{job_id}` → progress events (same step shape)
- `GET /documents` → `[{doc_id, title, doc_type, pages, chunks, entities, ingested_at}]`; `DELETE /documents/{doc_id}` (removes chunks, vectors, graph contributions)
- `POST /chat` `{query, practice_area, engine: standard|hyde|graph|all, hyperparams?, enabled_nodes?, enabled_edges?, graph_filter?, doc_filter?}` → `{run_ids, results:[{engine, answer, citations[], gaps[], retrieved:[Hit + chunk preview], timings}]}` (engines run concurrently for `all`)
- `WS /ws/chat` — client sends the same body; server streams `stage_start|stage_end|token|result|error` per engine

**Tab 2 — Knowledge graph**
- `GET /graph?doc_ids&entity_types&relation_types&min_confidence&limit&center_id&hops` → `{nodes:[{id, label, type, aliases, degree, doc_ids, community}], links:[{id, source, target, predicate, confidence, evidence_chunk_ids}], truncated}`
- `GET /graph/nodes/{id}`, `GET /graph/edges/{id}` → detail + evidence chunks with provenance
- `GET /graph/stats` → counts by type/predicate
- `PUT /graph/scope` `{entity_ids?, entity_types?, relation_types?, blocked_node_ids?, blocked_edge_ids?, apply_to_retrieval}` → `{scope_id}`; `/chat` and `/workflow/run` accept `graph_filter` inline or `scope_id`

**Tab 3 — Workflow DAG**
- `GET /workflow/topology?engine=` → `{nodes:[{id, label, kind, default_enabled, required}], edges:[{id, source, target, default_enabled}]}`
- `POST /workflow/validate` `{enabled_nodes, enabled_edges}` → `{valid, reason?, effective_plan[]}`
- `POST /workflow/run` (same body as `/chat`, one engine) → `{run_id}`; `WS /ws/workflow/{run_id}` → `node_start | node_end{id, ms, output_summary, skipped} | edge_active | result`

**Tab 4 — Hyperparameters & telemetry**
- `GET/PUT /config/hyperparams` (validated; changing chunk params returns `reindex_required: true`), `POST /config/hyperparams/reset`
- `POST /config/reindex` → job (same job/WS shape as ingest)
- `GET /telemetry/kpis?engine&practice_area&since` → `{<engine>: {recall: {value, n}|null, faithfulness, er_accuracy, latency: {retrieval_ms, graph_ms, llm_ms, total_ms, p50, p95, n}}}`. `null` means "not measured"; there is never a default number.
- `GET /telemetry/runs?limit&engine`, `GET /telemetry/runs/{run_id}` (state snapshot, secrets excluded)

**Tab 5 — Comparative analysis & live benchmark**
- `GET/POST /eval/sets` (upload gold JSON/CSV, validated), `GET /eval/sets/{id}`
- `POST /benchmark/run` `{eval_set_id, engines[], hyperparams?, repeats, warmup, judge_enabled}` → `{benchmark_id}`; `WS /ws/benchmark/{id}` → per-question/per-engine progress + running aggregates
- `GET /benchmark/{id}` → `{config, per_engine: {kpis, per_question[]}, created_at}`; `GET /benchmark/{id}/export?format=csv|json`
- `GET /benchmark/reference` → expectation constants from `docs/reference_expectations.yaml`, each tagged `{"kind": "reference_expectation"}`. The UI draws them as dashed comparison lines and never mixes them into measured series.

## 4. Data model
```
Provenance: doc_id, source_path, sha256, filename, doc_type (pdf|docx|json|csv), title, loader,
            page (nullable), section_path ["Part II","Sec 194C","(2)"], clause_id, char_start, char_end,
            practice_area_tags[], jurisdiction="IN", effective_date?,
            amendment_kind? (prospective|retrospective|clarificatory|none), ingested_at, ingest_job_id
Chunk:      chunk_id (= sha1(doc_id + char_start + char_end)), text, token_count (bge tokenizer),
            is_atomic_clause, provenance, entity_ids[], relation_ids[], embedding_windows,
            hyperparams_snapshot {chunk_size, overlap}
Entity:     entity_id (canonical slug), canonical_name,
            type ∈ {Statute, Section, Rule, Authority, Organization, Obligation, Penalty, Control,
                    Clause, Indemnity, MAC, Threshold, Amount, Date, Concept},
            aliases[], mentions[{chunk_id, surface, span}], confidence, merge_log[{from, reason, score}]
            (Node2Vec vector stored separately, keyed by entity_id)
Relation:   relation_id, source_id, predicate ∈ {AMENDS, CLARIFIES, REFERS_TO, ADMINISTERED_BY, IMPOSES_PENALTY,
            REQUIRES, EXEMPTS, MAPS_TO_CONTROL, INDEMNIFIES, TRIGGERS, LIMITS, DEFINES, ISSUES, SUPERSEDES, ACQUIRES},
            target_id, confidence, evidence_chunk_ids[], extractor_model, prompt_version
GraphAdjacency (dual index, step 5): entity_id → [(predicate, target_id, relation_id)];
            plus chunk ↔ entity inverted index for graph→chunk expansion
```
Chroma holds chunk text plus flattened provenance metadata (lists JSON-encoded, since Chroma metadata is scalar-only). Full objects live in a SQLite `chunks` table keyed by `chunk_id`, so every citation resolves to doc/page/section.

## 5. UI toggles → runtime behaviour
### Tab 3 (workflow DAG)
Nodes: `expand, vector, bm25, graph, fuse, rerank, synthesize`. Edges: `expand→vector|bm25|graph`, `vector|bm25|graph→fuse`, `fuse→rerank`, `rerank→synthesize`.

On each request `workflow/topology.py` turns `enabled_nodes`/`enabled_edges` into a topology and `builder.py` compiles a LangGraph for it (compiled graphs cached by topology hash). A disabled element is **not executed**: no hidden work and no timing recorded. Fallbacks:
- `expand` off → `expanded_queries = [query]`
- `vector`/`bm25`/`graph` off, or its incoming/outgoing edge off → that source contributes nothing
- `fuse` off → the single remaining list, or score-normalised concatenation in source priority
- `rerank` off → keep fused order
- `synthesize` off → retrieval-only result (`answer = null`, chunks returned)

Validation (`/workflow/validate`, enforced again in `/workflow/run`): at least one retrieval source must reach `fuse` or the output, otherwise 422 with a reason. A Graph-engine run with `graph` off is labelled "hybrid without graph" in its run record. Every run stores its effective topology so benchmark results can be attributed to ablations.

### Tab 2 (KG canvas)
Two separate layers so a view filter is never confused with a retrieval change:
- **View filter** (client-side, default): selecting/hiding nodes, edges and types affects rendering only.
- **Retrieval scope** (opt-in, "Apply to retrieval", `apply_to_retrieval=true`): sent as `graph_filter`. `GraphRetriever` restricts seed entities to allowed ids/types, skips `blocked_*` ids and relation types outside the allowlist during traversal, and drops hits traced to unselected nodes. Vector/BM25 hits are unaffected unless `doc_filter` is also set. The run record stores the filter and the chat UI shows a "graph scope active" badge.

## 6. Evaluation design
All values are measured. Nothing is seeded or hardcoded.

**Gold set** (`data/eval/*.json`, validated by `schemas/eval.py`):
`{qid, question, practice_area, gold_evidence:[{doc, page?, clause_id|section}], reference_answer?, answerable, gold_triples?:[{source_surface, predicate, target_surface}], surface_links?:[{surface, canonical}], status: unreviewed|approved}`. Only `approved` items are scored.

1. **Retrieval Context Recall.** Evidence units match on `(doc, clause_id/section[, page])`, not chunk ids, so chunker changes don't invalidate the gold set. RCR(q) = |gold units covered by final context chunks| / |gold units|, at the context size actually sent to the LLM (secondarily at `top_k`). Aggregate = macro mean over answerable questions, with n.
2. **Faithfulness (0.0–1.0).**
   - (a) An LLM extracts atomic claims from the answer, excluding gap-disclosure sentences.
   - (b) A deterministic check requires each claim to have ≥1 citation and every cited `chunk_id` to be in the retrieved set.
   - (c) A judge LLM (temperature 0, own role/model, structured output) labels each claim against *only its cited chunk text*: supported = 1, partial = 0.5, unsupported / uncited / fabricated citation = 0.

   Faithfulness = mean over claims. Also reported: strict score (supported only) and citation-validity rate. Unanswerable questions additionally score "correct abstention" (explicit gap disclosure, no unsupported claims). The judge is calibrated on ~30 human-labelled claims and agreement (Cohen's κ) is stored in the report.
3. **Entity-Relation Resolution Accuracy.** Graph engine only; other engines report `null`/"n/a", not 0.
   - Entity accuracy = correct canonical assignments / total gold `surface_links`.
   - A gold triple is resolved if the graph has an edge between the correctly resolved canonical entities with a matching predicate (synonym groups allowed).
   - Headline KPI = triple resolution accuracy; entity accuracy and relation precision/recall/F1 are sub-metrics. Computed at ingest and after re-normalisation, independent of queries.
4. **Latency (ms).** One `perf_counter_ns` span per node via `telemetry/timers.py`.
   - `retrieval_ms` = query embedding + vector + BM25 + RRF + rerank
   - `graph_ms` = entity linking + traversal + graph→chunk expansion
   - `llm_ms` = HyDE generation + synthesis (time-to-first-token also recorded)
   - `total_ms` = wall-clock of the run; `other_ms = total − Σ buckets` is exposed. Parallel branches make Σ spans exceed wall-clock on those segments; this is documented in the UI.

   Benchmarks discard warm-up runs, repeat N times, and report mean/p50/p95 with a cold/warm flag. LLM provider and model are recorded with every result, because network variance dominates `llm_ms`. The PDF's reference latencies live only in `docs/reference_expectations.yaml` and appear only as labelled comparison overlays.

## 7. Build order
Each step = small commits, tests, and a PROGRESS.md update.

1. **Config, schemas, LLM factory, timers.** *Risk:* schema churn → `schema_version` on models, migration notes.
2. **Ingestion + provenance** (loaders, sha256 dedupe, SQLite doc/chunk tables). *Risk:* `unstructured` system deps (poppler/tesseract) and scanned PDFs → document prerequisites, `pypdf` fallback, flag low-text pages; DOCX has no pages → use section path as locator.
3. **Tokenizer + clause-aware chunker.** *Risk:* clause regexes brittle across statutes/contracts; oversize clauses → golden-file tests on sample docs, atomic-oversize policy with hard cap + warning.
4. **Embeddings + Chroma + BM25** (windowed bge embedding per §0). *Risk:* bge-large CPU speed/memory → batching, on-disk embedding cache keyed by chunk hash; Chroma scalar-only metadata → provenance in SQLite.
5. **CO-STAR/guardrails + citation validator.** Pure functions, heavily unit-tested; snapshot tests of prompt assembly.
6. **Standard RAG vertical slice** (LangGraph skeleton + `/chat` + timings). Proves the end-to-end path early. *Risk:* LangGraph API drift → pin versions.
7. **Gold-set drafting tool (7a) + minimal approved gold set + RCR + latency.** Gives measurement before more engines exist. *Risk:* small or unreviewed gold set → report gold size and % reviewed on every result.
8. **HyDE retriever.** *Risk:* hallucinated hypotheticals pollute retrieval → always fuse with the original query, log hypotheses, attribute HyDE LLM time to `llm_ms`.
9. **Entity/relation extraction + normalisation + GraphStore + Node2Vec.** *Risks:* invalid JSON/cost → structured output, retries, chunk-hash cache, concurrency limit; wrong merges poison the graph → alias table first, thresholded and logged similarity merges; Node2Vec unstable on tiny/disconnected graphs → fixed seed, per-component walks, fallback to mean of neighbour text embeddings.
10. **Graph retriever + hybrid workflow + RRF/rerank + toggles/graph_filter.** *Risks:* combinatorial toggle states → table-driven fallback tests; reranker latency → cached model load, configurable.
11. **Faithfulness judge + ER accuracy + benchmark runner.** *Risks:* judge bias/non-determinism → temperature 0, separate model, calibration set; benchmark cost → `repeats` and question caps with a cost estimate before running.
12. **Remaining routers + WebSockets.** Contract tests against `schemas/api.py`; export OpenAPI to `docs/openapi.json` for frontend typing.
13. **Frontend:** shell + typed API client → Tab 1 → Tab 4 → Tab 2 → Tab 3 → Tab 5. *Risks:* 3D graph performance beyond a few thousand nodes → server-side `limit`, community collapsing, `truncated` flag; React Flow drifting from backend topology → render `/workflow/topology` rather than hardcoding.
14. **Hardening:** end-to-end test on a sample corpus, README/setup docs, secrets scan, final PROGRESS.md.

Cross-cutting risks: confidential client documents (`data/raw` stays ignored, no document text in logs); pinned dependencies for Python 3.11 (node2vec/gensim, unstructured); reproducibility (seeds, model and prompt versions recorded in every run).
