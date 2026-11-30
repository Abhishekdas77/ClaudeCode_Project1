# PROGRESS

## Phase 8 — Review pass: tests, e2e, CLAUDE.md audit, hardening
**Done**
- Backend 390 passed / 1 skipped (was 385); frontend `npm run build` (tsc strict + vite) clean, 210 vitest tests pass. There is no ESLint config in the frontend: `tsc --noEmit` strict is the only static check
- `scripts/e2e.sh` (+ `scripts/e2e_check.py`, stdlib only): starts the backend on a throw-away index, uploads all 12 SAMPLE files, asks one gold question per practice area on each engine (9 chats), runs a 6-question benchmark and asserts the 4 KPIs are populated per engine (recall, faithfulness, latency total + retrieval/graph/LLM split; entity-relation accuracy for graph, "not applicable" for the others by design). Default is hermetic (offline LLM stand-in, heuristic extractor, no credits; the run is labelled OFFLINE because faithfulness is then a lexical proxy). `E2E_REAL_LLM=1` uses the key in .env. Passed in 85 s
- Hardening: `LLM_TIMEOUT_S` (60) and `LLM_MAX_RETRIES` (2) now passed to the provider client (they were unset); synthesis LLM failure returns a clear "No answer generated" with the retrieved sources and a gap, no longer an empty answer reading "Synthesis disabled"; HyDE tolerates failed passages and stops after 2 failures; `/chat` returns 504 after `chat_timeout_s` (300) and `/chat/stream` ends with an `error` event; uploads reject empty files, invalid JSON, non-UTF-8 CSV and requests over 200 MB in total (per-file 50 MB, type, magic bytes, file count and filename sanitising already existed)
- Secrets / hardcoding: no key in any tracked or untracked file other than the git-ignored `.env` (searched for the actual key value too); `.env.example` updated. 450/1200/850 occur only in CLAUDE.md, `docs/reference_expectations.yaml` (served as `kind: reference_expectation`) and tests; no source file uses them as results
- `.gitignore` now ignores `*.whl` (a stray `backend/langgraph-*.whl` sits in the tree)

**CLAUDE.md audit gaps (not fixed)**
- Recharts is in the fixed stack for Tabs 4 and 5 but is not a dependency and is not used; the charts are hand-built SVG
- Python 3.11 is required; this environment runs 3.14
- UnstructuredPDFLoader / Docx2txtLoader are implemented but `unstructured`, `langchain-community`, `docx2txt` are not installed here, so the PyPDF / python-docx fallbacks are what run (Unstructured path tested with a stub only)
- `langchain-anthropic` is not installed (Anthropic path tested with stubs; the OpenAI-compatible path is the one exercised)
- "Small commits": the repo has no commits yet (everything is staged)
- Entity-relation resolution accuracy with the heuristic extractor is low (dry run: 8% of gold relations, 49% entity links); no LLM-extractor quality number yet

**Known issues**
- A `/chat` that times out leaves its worker thread running until the LLM call returns or times out (threads cannot be cancelled)
- Offline-mode benchmark numbers are plumbing checks, not quality results; the cross-encoder was off in the e2e run (`E2E_RERANK=cross_encoder` to include it)
- Later engines in a multi-engine run can benefit from the query-embedding cache the first one filled (visible as a 19 ms Graph chat after Standard); the benchmark's warmup step is meant to level this, single chats are not

## Phase 7e — Tab 4: Hyperparameters & KPIs (frontend/src/{telemetry,components/telemetry,store,tabs}; backend config/telemetry routes, indexer)
**Done**
- (a) Four cards: Chunking (size 600 / overlap 60), Multi-HyDE N=3, hop radius k=2, RRF alpha=60. Number field + slider per value, ranges and defaults come from the backend model (`GET /hyperparams` now returns `defaults` and `ranges`), staged edits with inline validation (whole numbers, range, overlap < size), per-card Apply, "Reset to default" (saves), modified/default badge, "applies from the next question" vs "re-index to apply to existing documents"
- Re-index: each chunk now records the chunk size/overlap that built it, so the app derives whether the index is `ok` / `mixed` / `unknown` (built before this was recorded: never claimed stale) / `none`. A notice names both settings; the Re-index button asks for confirmation, then `POST /reindex` streams the 6 steps. It rebuilds the WHOLE index from the original files (graph, vectors, chunks, BM25 recreated, nothing merged, each document keeps its practice-area tag), refuses without touching anything when an original file is missing (lists them), reports files changed since first ingest, and keeps the old index if loading/chunking/extraction/embedding fails
- (b) Four KPI tiles for the selected engine (toggle bound to the global engine), live from `/kpis` (refresh every 10 s, manual refresh, trend length 10/30/100): recall, faithfulness, entity-relation accuracy (headline = gold relations resolved at build time, entity resolution beside it, graph engine only), latency (mean/p50/p95 of live chat queries). Each shows its source (benchmark run id, question count, "offline run") and a sparkline of the last N measured points (latency: per chat query; quality: per question of the latest benchmark; a missing value is a gap, not interpolated). NEW backend: `/kpis?n=` returns `series`
- (c) Latency breakdown: stacked bar per engine (retrieval / graph traversal / LLM inference + the un-attributed remainder), colours checked with the dataviz validator (light surface: 3 slots pass adjacent and all-pairs; aqua is 2.74:1, so value labels and a full data table accompany the bar), 2 px gaps, selected engine highlighted
- "No data yet" / "Not applicable" states with the reason on every tile and on the bar; a failed refresh keeps the last numbers but says they are stale and from when; load and save failures have retry
- Also: `serve --extractor auto|llm|heuristic` (control whether upload/re-index spends LLM credits)
- Tests: frontend 147 (validation, sparkline geometry, tile model, store save/reset/validation errors/KPI staleness/re-index stream incl. missing files and mid-stream failure), backend 381 (index state, defaults/ranges, re-index rebuild incl. stale-graph, tag-preservation and whole-index replacement checks, refusals, failure keeps the old index, KPI series, chunk stamping); the key re-index tests were mutation-checked (one mutation exposed a missing test, now added)
- Verified in headless Chrome against the real backend and real LLM: empty states, validation of every field, saving/reset, the notice -> confirm -> 6-step re-index (22 -> 29 chunks, state consistent at 300/30), missing-original refusal, live tiles equal to the API numbers, live refresh picking up a new chat within 3 s, per-engine switching, benchmark tiles equal to the result file (offline run badge), blocked API / failed save / stale KPI notice

**Next**
- Tab 5 (benchmark)

**Known issues**
- Quality KPIs (recall, faithfulness, ER) exist only per benchmark run (they need gold questions), so their "trend" is across the questions of the latest run, not across time, and they do not update from chat. They show "No data yet" until a benchmark has run
- The offline dry-run in the repo (`data/eval/results/dryrun6-offline.json`) is what the tiles showed in testing: its faithfulness is a lexical proxy (badged), and its ER numbers (8.2% relations, 48.7% entities) come from the heuristic extractor on 6 questions
- Re-index is not fully transactional: a failure before the final write phase leaves the old index intact (tested), but an I/O error during the last write could leave it empty. Indexes built before chunk settings were recorded show as "unknown" until re-indexed
- Real measurement worth noticing: with the real LLM, one HyDE query took ~43 s (4 LLM calls + cold embedding) against 8-11 s for Standard/Graph on this machine; cold model loads are included in these live means
- Re-index through the server uses the configured extractor: with an LLM key set it calls the LLM for every chunk unless the server was started with `--extractor heuristic`
- Not tested: narrow screens, Firefox/Safari, keyboard use of the sliders beyond native behaviour; the browser scripts were ad hoc and are not committed

## Phase 7d — Tab 3: Workflow (frontend/src/{workflow,components/flow,store,tabs}; backend routes/workflow.py)
**Done**
- React Flow canvas of the selected engine's DAG, loaded from `GET /workflow` (Graph: Query Expansion -> Vector | BM25 | Graph traversal -> RRF Fusion -> Rerank -> Evidence check -> Synthesis, plus the conditional cycle Evidence check -> Expand +1 hop -> Graph traversal; HyDE and Standard are shorter chains). Layout is computed (ranks from the unconditional edges; the hop node hangs below the evidence check; back edges found by rank, not by traversal order)
- Every node has an on/off switch and every edge the backend can cut has one at its midpoint (`POST /workflow/toggle`: optimistic, serialised, rolled back with a banner on failure; state lives on the server so it survives reloads and also applies to the chat tab). Off = greyed + dashed (an edge next to an off node is dashed too). The 4 edges the backend cannot cut show a lock with the reason instead of a fake switch. NEW backend: the cyclic edge `evidence_check->expand_hop` is toggleable (off = no extra hop; tested)
- Test query box runs the pipeline over `/chat/stream` and animates it from the node events: running (pulse, animated incoming edge) -> done with duration badge / skipped / error, `xN` for repeated nodes and edges in the hop cycle; per-node expandable input/output preview (the node's "I/O" button opens its row in the execution trace below the canvas, which lists every run of every node); answer rendered with citation chips and the latency/gap footer
- "Compare variations" (`POST /workflow/compare`, SSE): the same question with the current toggles, then with everything on (sequential, so timings are not skewed), live node events for both. Shows: configuration difference, retrieved chunks (shared / only current / only all-on, rank change, overlap), word-level answer diff or side-by-side, latency per bucket with deltas, KPI table. A gold question adds recall and entity-linking/relation KPIs (via the benchmark runner); "score faithfulness" adds the judge (extra LLM calls, opt-in). KPIs that cannot be measured show a dash with the reason, never a default. Ablation runs are not added to the chat KPI history; one comparison at a time (409)
- Tests: frontend 120 (layout, trace reducer incl. cycle counts, word diff, chunk diff, latency/KPI rows, formatting, store: toggle optimistic/rollback/serialisation, run and compare streams), backend 371 (compare: both phases, identical config, gold KPIs, failures, locking, cyclic edge toggle); mutation-checked
- Verified in headless Chrome against the REAL backend and the real LLM (Sonnet 5.5 via OpenRouter): DAG render, toggles persisting server-side, locked edge, live animation with real durations, hop cycle (graph x3, hop x2, cyclic edge x2; cutting the edge gives one pass), ad-hoc compare, gold compare with faithfulness scoring, load failure, network failure (rollback + errors + recovery), Standard and HyDE DAGs

**Next**
- Tab 4 (hyperparameters + KPIs), Tab 5 (benchmark)

**Known issues**
- Toggles are global (not per engine and not per tab): changing them here also changes what the chat tab does
- 4 edges cannot be cut (fuse->rerank, rerank->evidence_check, evidence_check->synthesize, expand_hop->graph, and vector->synthesize for Standard/HyDE): the backend only supports bypassing them through node toggles
- The hop cycle only fires when evidence is judged insufficient; to see it on the sample corpus raise "min evidence chunks" (tested with 20)
- A comparison is ONE run per configuration: latency (model loads, network) and LLM wording vary between runs, so word-level answer diffs are noisy (25% shared words in the test) and small deltas are not evidence. In the real run all-on scored lower faithfulness (27% vs 77%) and citation validity than the reduced configuration; that is a single sample, worth repeating before concluding anything
- Entity-linking / relation KPIs exist for the graph engine on gold questions that have entity annotations; others show a dash with the reason
- Cold-start model loads dominate the first durations (vector 12 s, rerank 30 s in the first run; warm: 0.7 s and ~13-20 s on this 4-core CPU)
- Comparison needs the LLM (`503` otherwise); with faithfulness on, a gold comparison took ~2 min and several LLM calls
- Not tested: node/edge keyboard operation inside the canvas beyond the switches being real buttons, narrow screens, Firefox/Safari

## LLM configuration (OpenRouter)
**Done**
- `.env` created (git-ignored, mode 600) with every variable from `.env.example`. LLM: `LLM_PROVIDER=openai` + `OPENAI_BASE_URL=https://openrouter.ai/api/v1` + `OPENAI_MODEL=anthropic/claude-sonnet-5.5` (OpenRouter's id for Sonnet 5.5) + the OpenRouter key in `OPENAI_API_KEY`
- New optional setting `OPENAI_BASE_URL` (any OpenAI-compatible endpoint), forwarded by `get_chat_model` only for the openai provider; documented in `.env.example`; `langchain-openai` installed; unit test added
- Verified with one live call (1.2 s, served by anthropic/claude-sonnet-5.5)
- Test isolation: an autouse fixture in tests/conftest.py ignores `.env` and the LLM environment variables, so a real key can never make the suite call a paid service (without it `test_cli` hung on live extraction calls)

**Known issues**
- With a key configured, `ingest` (CLI and API) now defaults to LLM entity extraction (`--extractor auto`) and `serve` answers with the real LLM: ingestion is slower and costs credits per chunk. Use `--extractor heuristic` / `--offline-llm` to avoid that
- The key was pasted in chat: consider rotating it on openrouter.ai once you are done

## Phase 7c — Tab 2: Knowledge Graph (frontend/src/{graph,components,store,tabs}; backend routes/graph.py)
**Done**
- react-force-graph-3d hosts the renderer, camera and orbit controls (slow auto-rotate, stops while hovering/dragging and resumes after 4 s; off by default under prefers-reduced-motion). Layout: Fibonacci sphere, fixed positions (no physics), nodes grouped into latitude bands by entity type (palette-slot order) or community; colour by type, size by degree; hover tooltips; edge labels (relation type) on hover/selection/focus; legend with counts; search (label + aliases, keyboard-operable combobox, flies the camera); practice-area filter (re-queries `/graph`); loading / empty / error / truncated states
- Click toggles a node or edge (white halo = selected, others dim); the click also opens the details panel (aliases, relations, evidence chunks, "Open full passage" reuses Tab 1's source drawer). Buttons: select all (every node in the view), clear, select neighbourhood (k hops, 1-6, from the selection or the opened entity), live counter "N nodes / M edges active", "apply to retrieval" switch
- Selection -> `POST /graph/selection` (debounced 250 ms, stale responses ignored, errors shown with Retry, also for an empty selection); the server's selection is adopted on first load. "Active" counts use the backend's exact semantics (selected nodes restrict entities; if any edges are selected, ONLY those relations are followed)
- Verified on the real corpus through the UI: with nothing selected the query links `section-143a-of-sita`; with only the CBDT entity selected it links nothing; with 143A + 2 hops it links it again; "apply to retrieval" off and Clear both restore it. Tab 1 answers show a "Graph scope active" badge
- Performance, 2,000 nodes / 3,637 edges (scripts/make_synthetic_graph.py), headless Chrome: 2 draw calls and 3 GPU geometries per frame (the library's own node/link objects: 5,637 draw calls, 3,665 geometries, ~3.5x more script time per mouse move); pick 0.28 ms, full recolour of every node+edge 1.5 ms, hover update 1.4 ms, JS heap 52 MB, graph on screen 1.5 s after navigation. Instanced nodes + one LineSegments + screen-space picking instead of per-object meshes and raycasting
- Colours: validated dark-mode palette (`validate_palette.js --mode dark --surface #1a1a19`): 8 slots PASS on adjacent pairs, FAIL on all pairs (the known cap); the band layout makes spatial neighbours slot neighbours; identity is also in the legend, tooltips and panel text. Nodes are unlit so rendered colour = validated hex (the host lights brightened them ~1.6x); dimmed/edge colours converted to linear
- Backend: `GET /graph/nodes/{id}` and `/graph/edges/{id}` (typed), `ChunkStore.chunk_areas()`, community ids and `stats()` cached by graph structure, `/graph` returns a plain JSONResponse, `/health` reads stats once. `/graph` for 2,000 nodes: 0.85 s -> 0.13-0.2 s warm (0.7 s first call), `/health` 220 ms -> 7 ms
- Tests: frontend 85 (layout, selection semantics, store sync incl. stale/failed requests, scene picking and colour/alpha state; mutation-checked), backend 361
- Fixed on the way: node-detail relations included edges between neighbours (24 listed vs degree 16; regression test); a banner above the canvas moved it under the cursor so deselect-by-click missed (now an overlay); sync status hidden for an empty selection; click now selects exactly what the tooltip showed; labels were huge on small graphs; polygonal nodes on small graphs

**Next**
- Tab 4 (hyperparameters + KPIs), Tab 3 (workflow), Tab 5 (benchmark)

**Known issues**
- FPS on a real GPU was not measured: headless Chrome rasterises in software (~2 fps for both approaches), so the claims rest on draw calls, geometry counts and CPU time. Please check smoothness on a real GPU; the numbers above are an argument, not a measurement of it
- Edge labels are shown only for hovered / selected (max 8) / opened edges; permanent labels for thousands of edges are unreadable and cost a texture each. Node labels: hovered, opened, searched (12) and the 8 best-connected selected nodes
- At low zoom, near-parallel edges can lie within a pixel of each other; the tooltip shows which one a click will take
- Selecting any edge restricts Graph RAG to exactly the selected relations (backend semantics), shown in the panel; "select all" selects nodes only
- The view is capped at 5,000 nodes (highest degree first, "truncated" note); not tested beyond 2,000
- The graph chunk is 427 kB gzip (three.js), loaded only when the tab opens. `window.__sphereScene` is exposed in dev builds only (used by the performance checks)
- The browser checks were scripted ad hoc and are not committed; drag-orbit, wheel zoom and the full interaction set were exercised via Chrome DevTools input events. Not tested: screen readers (the canvas has a text alternative, search + panel are the keyboard path), narrow screens, Firefox/Safari
- Communities are now computed once on the full graph, so a node keeps its community under view filters (previously recomputed per subset)

## Phase 7b — Tab 1: Ingestion & Chat (frontend/src/{components,store,lib,tabs})
**Done**
- (a) Drag-and-drop / browse uploader (PDF, DOCX, JSON; client-side type/size/empty/duplicate checks, server errors shown per file). Each file is its own ingest job (`POST /api/ingest?stream=true`, sequential), so the 6-step indicator and the stats (chunks, entities, relations, avg/max tokens, extractor) are truly that file's. A job that "succeeds" but extracts no text is shown as failed. Cancel / remove / clear
- (b) Practice-area dropdown + the active guardrail rules, fetched from the new `GET /api/guardrails` (single source: `app/prompts.py`). (c) Engine selector. Both are bound to the global store (same state as the top bar)
- (d) Chat console over `POST /api/chat/stream`: live workflow-node progress, then the validated answer as markdown (GFM tables, raw HTML not interpreted). Inline tags become numbered chips; chips and the Sources list open a side panel with the full chunk (`GET /api/chunks/{id}`, new): document, page, cited section, all sections, text. Esc closes
- (e) Footer per answer: measured latency split (retrieval / graph traversal / LLM / other + total, with the backend's `timings_note`), "Evidence gap" badge with the reasons, citation-check and engine-error details
- (f) "Run same question on all 3 engines": three cards side by side. Engines run one after another (not via `engine=all`) so no engine's timings are inflated by the others competing for the CPU
- Loading skeletons, empty states (no documents / no chat), error states with hints (no LLM, API unreachable incl. proxy 502/503/504, 4xx file errors, failed chunk fetch, SSE cut off) and Retry; uploads and chat runs live in Zustand stores, so they survive tab switches
- Tests: 38 frontend unit tests (vitest: SSE parser incl. chunk-boundary/CRLF/partial frames, ingest step reducer, citation linking, file checks, HTTP failure classification, latency helpers); 2 new backend API tests. Backend 358 passing
- Verified in headless Chrome against the real backend (real bge-large + reranker, sample corpus, offline LLM): real-file drop + browse, per-step captions of one file through all 6 steps, server-side rejection of a fake PDF, live node events, chips -> panel, compare timeline Standard -> HyDE -> Graph, gap badge (retrieval disabled via /workflow/toggle), 503 no-LLM, API-down, Retry after recovery; no console errors
- Fixed on the way: API `citations[].section` was null for DOCX/JSON chunks while the inline tag showed the section (now the same fallback to the first of `sections`; test fails without the fix); the dev proxy's bare 502 was shown as a server error with a nonexistent request id (now "cannot reach the API"); generated request types made defaulted fields required (`--default-non-nullable false`)

**Next**
- Tab 4 (hyperparameters + KPIs), then Tabs 2, 3, 5
- Real-LLM run of this tab once a key is configured

**Known issues**
- "Streaming answers" = live node progress, then the answer appears when synthesis ends. Token streaming is deliberately not done: citations are validated after generation (invalid ones are stripped), so streaming raw tokens would show citations that are later removed
- One ingest job per file repeats the per-run work (graph merge, Node2Vec, engine rebuild); a large batch is slower than one multi-file request. Steps 2-6 are only batch-level in the backend, so per-file indicators required this
- The browser Stop/Cancel only stops reading; the server finishes the run/job anyway
- Compare mode is sequential, so it takes the sum of the three engines' times (Graph includes ~13 s of CPU cross-encoder reranking, see Phase 6)
- The answers seen in testing came from the offline extractive stand-in (labelled in the answer); LLM-written answers are untested in the UI
- Browser checks were scripted ad hoc (not committed); there are no component/E2E tests in the repo, and OS-level drag-and-drop was exercised with synthetic DragEvents only. Not tested on narrow screens or browsers other than Chrome
- The status chip polls every 15 s, so it can lag a backend restart by up to that long
- Response types for chat/ingest/documents are still hand-written in `src/api/responses.ts` (backend has no `response_model` for them); chunk and guardrail types are generated

## Phase 7a — Frontend shell (frontend/)
**Done**
- Vite 8 + React 19 + TypeScript 5.9 (strict) + Tailwind 4; `npm run build` passes (type-check + bundle, ~75 kB gzip JS)
- App shell: top bar ("Multi-RAG Benchmark – PwC India Advisory"), global Practice Area (Tax / GRC / Deals) and Engine (Standard / HyDE / Graph) selectors, 5-tab navigation, API status chip (live `GET /api/health`: unreachable / no LLM / offline LLM / connected)
- Zustand store (`src/store/useAppStore.ts`): practice area, engine, active tab; persisted to localStorage, invalid stored values fall back to defaults
- Typed API client: `npm run gen:api` exports `docs/openapi.json` (`scripts/export_openapi.py`, no models/indexes needed) and generates `src/api/schema.d.ts` with openapi-typescript; `src/api/client.ts` wraps openapi-fetch. Checked that a bad engine, bad practice area, unknown route and wrong query-param type are compile errors
- Theme: neutral palette + orange accent defined once in `src/index.css` (`--color-accent-*`); accessible radiogroup and WAI-ARIA tabs (arrow keys, Home/End)
- Five placeholder tabs (`src/tabs/*`) reading the global store; dev proxy `/api` -> :8000
- Verified in headless Chrome against the running backend: render, selector + tab clicks, persistence across reload, keyboard navigation, corrupt-storage fallback, no console errors. No automated frontend tests yet

**Next**
- Tab 1 (ingest SSE + chat), then Tab 4, Tab 2, Tab 3, Tab 5 (build order in ARCHITECTURE.md §7)
- Add `response_model`s to the backend routes so responses are typed in the generated client

**Known issues**
- Response bodies are untyped in the generated schema (`{}`): backend routes return plain dicts. Hand-written shapes live in `src/api/responses.ts` (only `Health` so far) and must be replaced by generated types
- TypeScript is pinned to 5.9: openapi-typescript 7 needs the JS compiler API, which TypeScript 7 does not provide (generation crashed on 7.0.2)
- `docs/openapi.json` and `schema.d.ts` are committed artefacts; re-run `npm run gen:api` after any backend route/schema change (no CI check yet)
- Chat SSE is a POST, so the browser `EventSource` cannot be used; Tab 1 will need fetch + stream parsing
- The `Deals` label maps to the backend value `deal`
- Frontend was not tested below ~1000 px width or in browsers other than Chrome

## Phase 6 — API (backend/app/api/)
**Done**
- FastAPI app under `/api` (`create_app(ctx)` in main.py; `python -m app.cli serve [--port] [--index DIR] [--offline-llm]` wires real bge + reranker + LLM in server.py)
- Endpoints: `POST /ingest` (multipart; `?stream=true` = SSE of the 6 steps, else job + `/ingest/jobs/{id}[/events]`), `GET /documents`, `GET /graph` (nodes/`links` with type, degree, aliases, practice_areas; filters practice_area/entity_types/predicates/min_confidence/limit/selected_only), `GET|POST /graph/selection`, `POST /chat` (1 engine or `all`, concurrent), `POST /chat/stream` (SSE `node` events, `result`, `done`), `GET /workflow`, `POST /workflow/toggle`, `GET|PUT /hyperparams`, `GET /kpis`, `POST /benchmark/run` (background; `?stream=true` or `/benchmark/runs/{id}/events`), `GET /benchmark/results/{run_id}`, `GET /benchmark/latest`, `GET /health`
- CORS for the Vite dev server (:5173), structured errors `{"error": {code, message, details, request_id}}` for every failure incl. 500s, request logging (method/path/status/duration/request id; no query string, bodies or question text)
- Run history (`runs.jsonl`) stores metrics only; `/kpis` aggregates latency/citation validity from it, and recall/faithfulness/ER from the latest benchmark file (`null` if none)
- 35 API tests (tests/test_api.py, fakes only); 356 passing overall; mutation-checked: selection ignored, CORS off, practice-area filter ignored
- Live proof (real bge-large + bge-reranker, 12-file sample corpus, fresh index in /tmp): ingest SSE through all 6 steps, `/chat` for standard / hyde / graph with citations + snippets + timings, chat SSE, selection, toggle, 3-question benchmark via HTTP

**Next**
- Frontend; real-LLM run of chat/benchmark once a key is configured

**Known issues**
- The live run used `--offline-llm` (no key configured): answers are an extractive stand-in, not LLM output (server and results are labelled offline)
- Graph engine reranks ~20 candidates with the CPU cross-encoder: ~12.8 s of its ~12.9 s retrieval time, versus ~0.3 s total for standard (which does not rerank). Latency comparisons between engines are dominated by this; decide whether standard/hyde should rerank too, or batch/limit candidates, before reading the latency KPI
- `/graph` returns edges under `links` (as in ARCHITECTURE.md and react-force-graph), not `edges`
- Paths are under `/api`; ARCHITECTURE.md's contract (WebSockets, `/config/*`, `/telemetry/*`) differs from the endpoint set requested for this phase, which was implemented as requested
- Single process: jobs, toggles and the KG selection live in memory (lost on restart); one ingest and one benchmark at a time
- Re-ingesting a file does not clean stale graph nodes (see Phase 3)

## Phase 0 — Project scaffold
**Done**
- Git repo initialised; folder skeleton (`backend/{app,tests}`, `frontend/`, `data/{raw,processed,eval}`, `docs/`)
- CLAUDE.md (permanent project memory), .gitignore, .env.example, README stub

## Phase 5 — Evaluation (backend/app/evaluation/)
**Done**
- recall.py (RCR: gold fact found if a same-doc chunk contains the evidence quote verbatim, token-containment >= 0.9, or starts in the gold section with >= 0.5 containment; reported on the LLM context and on all candidates), faithfulness.py (LLM claim decomposition + LLM entailment judge seeing only cited chunk text; supported=1 / partial=0.5; strict variant; citation validity; uncited claims), er_accuracy.py (graph-build entity resolution + triple recall/precision/F1; query-time entity-linking P/R/F1 + triple coverage for the graph engine), latency.py (mean/p50/p95 + bucket shares from measured timings), aggregate.py (overall / by type / by practice area), runner.py (async + semaphore, warm-up discarded, results JSON), gold.py (stratified `--limit`)
- CLI: `python -m app.cli benchmark --run-id X [--limit N] [--engines ..] [--concurrency N] [--warmup N] [--rerank ..] [--offline-llm]`; results in data/eval/results/<run_id>.json
- 313 tests passing (mutation-checked: partial-credit score, p95, over-merge penalty)

**Next**
- Run on a configured LLM; API/WebSocket layer; UI

**Known issues**
- A run with `--offline-llm` uses an extractive stand-in and a lexical proxy judge: its faithfulness/answers are NOT LLM quality results (the result file and report are labelled `llm_mode: offline`)
- Graph-build triple precision is a lower bound (gold lists only triples the questions need)
- With concurrency > 1 latency includes contention; default is 1
- Judge parse failures count as unsupported (reported as `judge_errors`)
- Fixed on the way: gap disclosures were counted as claims; a citation tag after a sentence's full stop was detached from it; a bare alias ("Section 12") matched nodes of every act

## Phase 4 — Engines (backend/app/engines/)
**Done**
- Three LangGraph StateGraphs sharing `RAGState` (state.py), the CO-STAR + guardrail prompt, one LLM and one synthesis node: `standard_rag` (vector -> synthesize), `hyde_rag` (Multi-HyDE: N passages from distinct angles -> embed as documents -> merge/dedupe -> synthesize), `graph_rag` (expand -> vector|bm25|graph in parallel -> RRF -> rerank -> evidence_check -> [cycle: expand_hop -> graph ...] -> synthesize)
- RRF (`fusion.py`, alpha from hyperparams), rerankers (bge cross-encoder or LLM, `none` supported), evidence check with hop-expansion loop capped by `max_iterations`
- Every node toggleable via `enabled_nodes` (disabled = passthrough, `skipped` event); KG selection (`selected_node_ids/selected_edge_ids`) filters entity linking and traversal; `area_filter` / `doc_filter` restrict corpora
- Synthesis: citations `[Doc · p.X · §Y]` mapped to chunk ids, post-validated (invented ones stripped + warned), explicit gap disclosure without calling the LLM when no evidence, "Unverified" banner when no valid citation survives
- Timings: retrieval_ms / graph_traversal_ms / llm_ms / total_ms (+ other_ms, node:<name>); per-node events (started + finished) to a sink and in state.events
- scripts/smoke_engines.py; 277 tests passing (mutation-checked: RRF formula, citation stripping, loop cap)

**Next**
- API/WebSocket layer, evaluation (RCR, faithfulness judge, ER accuracy), benchmark runner

**Known issues**
- Smoke test with a REAL LLM was not run: no project API key is configured (only offline stand-in run via `--offline-llm`); run `python3 scripts/smoke_engines.py` once `.env` has LLM_PROVIDER/key/model
- `enabled_edges` is in the state but not enforced yet (node toggles only)
- Evidence check is a heuristic (chunk count + linked-entity coverage), untuned
- Cold-start timings (model loads) dominate single smoke runs; they are not benchmark numbers
- Fixed on the way: entity surface forms were not stored as aliases, so bare "Section 143A" in a query did not link to the section node

## Phase 3 — Pipeline steps 4-6: embeddings, stores, indexer, CLI
**Done**
- embeddings.py: `BgeEmbedder` (1024-dim + L2-norm asserted, query instruction prefix, batching, disk cache, windowed mean-pool for >510-token chunks); `Node2VecEmbedder` (node2vec lib when importable, else same biased walks + PPMI-SVD)
- graph_store.py: `GraphStore` ABC, `NetworkXGraphStore` (MultiDiGraph, JSON persistence, k-hop neighbors, subgraph, shortest paths, `GraphFilter` select/block nodes+edges, UI JSON export, entity linking, chunk<->entity mapping), `Neo4jGraphStore` stub with identical interface
- vector_store.py: Chroma HNSW (cosine, ef_construction 200 / ef_search 100 / M 16) with practice-area + doc filters; SQLite `ChunkStore` (citation provenance); `BM25Index` from the same chunks
- indexer.py: steps 1 -> 5 dual index (vector + BM25 + graph adjacency, chunk<->entity mapping, `graph_hits_to_chunks`); heuristic_extraction.py: offline rule-based extractor
- CLI: `python -m app.cli ingest data/raw [--practice-area tax] [--extractor auto|llm|heuristic] [--out DIR] [--json]`
- Real run on the sample corpus (bge-large on CPU, heuristic extractor): 12 files / 12 docs / 22 chunks, avg 195.4 tokens per chunk (max 501), 164 entities, 123 relations; total 74 s cold (embedding ~69 s), ~5 s with warm cache
- 223 tests passing (1 skipped: node2vec library backend)

**Next**
- Retrievers (standard / HyDE / graph), RRF fusion, reranker, LangGraph workflow, then API + evaluation

**Known issues**
- No LLM key is configured here, so the stats above come from the *heuristic* extractor: entity/relation counts and quality are NOT representative of LLM extraction (e.g. 80 of 164 entities are per-document clause headings; only 1 ISSUES / 1 AMENDS / 1 CLARIFIES relation is found)
- `node2vec` 0.5.0 + `gensim` 0.10.1 were pip-installed, but gensim fails to import against the installed scipy 1.18 (`scipy.linalg.triu` removed), so the SVD fallback is what actually runs; fix by pinning scipy<1.14 or a newer gensim
- Re-ingesting a document replaces its chunks/vectors but does not remove stale nodes/edges from the graph; entity ids are slugs, so a rebuild from scratch is the clean way to reset
- `--practice-area X` on a directory ingests only files whose *name* implies X (plus unlabelled files), not "tag everything as X"
- BM25 uses Lucene-style idf (classic Okapi idf is zero for terms in half the chunks, which broke small-corpus matches)
- Real-model/real-LLM timings are CPU-only on 4 cores

## Phase 2 — Pipeline steps 1-3 (backend/app/pipeline/)
**Done**
- ingestion.py: PDF (UnstructuredPDFLoader -> PyPDF fallback), DOCX (python-docx, Docx2txtLoader fallback), JSON/CSV; Documents carry doc_id, filename, page, section(s), practice_area, ingest_timestamp, content_hash (+ file sha256); running page headers/footers stripped
- chunking.py: RecursiveCharacterTextSplitter, bge token length, 600/60 defaults, clause/sub-clause regex separators; pages of a PDF are merged first so clauses spanning pages stay whole; `clause_integrity` metric
- entity_extraction.py: pydantic Entity/Relation, structured output, retry with error feedback, grounding/vocabulary/endpoint validation, on-disk cache keyed by prompt version + model + chunk text
- tokenization.py: BgeTokenizer (512 check) + EntityRegistry (alias table, structured section keys, acronym, guarded fuzzy) + normalise_extractions; aliases.json seed
- Tests: 153 passing overall (SPA clause integrity 12/12 clause-aware vs 9-11/12 plain splitter)

**Next**
- Embeddings (windowed bge for >510-token chunks), Chroma + BM25 + graph store, Node2Vec

**Known issues**
- UnstructuredPDFLoader path is only tested with a stub: `unstructured`/`langchain-community` are not installed here
- 600-token chunks can exceed bge's 510 content tokens (e.g. a 509-token chunk fits, larger ones need windowed embedding, per ARCHITECTURE.md decision)
- Extraction is only tested with a scripted fake LLM; no real-model quality or cost numbers yet
- Heading detection is regex-based (Section/Rule/Clause/Article/Para/Finding/Note + dotted numbers); unusual layouts need new patterns
- Entity fuzzy threshold (0.88) is untuned
- Orchestration/writing to indexes is not wired yet (no CLI/API)

## Phase 1b — Sample corpus + gold set
**Done**
- 12 synthetic files in data/raw/SAMPLE_* (4 per practice area; PDF, DOCX, one JSON rate table), each labelled "SYNTHETIC SAMPLE – for benchmarking only"
- data/eval/gold.json: 36 questions (12 per area; 4 each of simple_keyword / multi_hop / vocab_mismatch) with answers, source facts (doc + section + verbatim quote) and gold triples; 56 entities with aliases
- scripts/generate_sample_corpus.py regenerates everything deterministically; data/README.md explains how to use real documents
- backend/tests/test_sample_corpus.py: every fact quote is checked against its section and the rendered file

**Next**
- Schemas, timers, ingestion (reads data/raw/); tests there should use this corpus

**Known issues**
- Gold set is author-written alongside the documents, so it is not independent; all questions are answerable (no abstention cases yet)
- ARCHITECTURE.md relation vocabulary extended with ISSUES, SUPERSEDES, ACQUIRES
- .gitignore now un-ignores data/raw/SAMPLE_*

## Phase 1a — Config + prompts
**Done**
- backend/app/config.py: `Settings` (pydantic-settings), `Hyperparams` (spec defaults, validated, per-request overrides)
- backend/app/prompts.py: CO-STAR builder, 3 guardrail blocks, `get_chat_model` factory (anthropic/openai)
- 46 pytest tests passing (CO-STAR elements, every guardrail rule, factory)

**Next**
- Schemas, timers, then ingestion (see ARCHITECTURE.md §7)

**Known issues**
- Flat `config.py`/`prompts.py` (as requested) differ from the `config/`, `llm/`, `prompts/` packages in ARCHITECTURE.md; reconcile when the modules grow.
- Model names must be set in `.env` (no defaults); LLM provider packages not installed here, so the factory is tested with stubs only.
- Dev env is Python 3.14, not the required 3.11.

## Phase 0.5 — Architecture
**Done**
- docs/ARCHITECTURE.md: module layout, LangGraph state, API contract, data model, toggle semantics, KPI methodology, build order
- Decisions recorded: windowed bge embedding for 600-token chunks, bge cross-encoder reranker, dense-only Standard RAG, LLM-drafted + human-approved gold set

**Next**
- Phase 1: config, schemas, LLM provider factory, timers (with tests)
- Confirm corpus location/format and default LLM provider/models

**Known issues**
- No application code written yet.
- docs/reference_expectations.yaml (PDF reference latencies, labelled as expectations) is referenced but not yet created.
