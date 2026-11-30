/** Hand-written response shapes (see the note in client.ts). Keep in sync with backend/app/api/routes. */
export interface Health {
  status: string;
  version: string;
  llm_configured: boolean;
  /** true: answers come from the extractive stand-in, not an LLM. */
  offline_llm: boolean;
  reranker: string | null;
  index: { chunks: number; vectors: number; entities: number; relations: number };
}

/** GET /api/documents */
export interface DocumentsResponse {
  documents: { doc_id: string; filename: string | null; doc_type: string | null; practice_area: string | null; chunks: number; ingested_at: string | null }[];
  total_chunks: number;
}

/** SSE `step` event of an ingest job (steps 1-6). */
export interface StepEvent {
  step: number;
  name: string;
  status: "running" | "done";
  done: number | null;
  total: number | null;
  detail: Record<string, unknown>;
}

/** SSE `done` event of an ingest job (IndexStats.as_dict). */
export interface IngestStats {
  files: number;
  documents: number;
  chunks: number;
  avg_tokens_per_chunk: number;
  max_tokens_per_chunk: number;
  entities: number;
  relations: number;
  extraction_errors: number;
  extractor: string;
  skipped_files: string[];
  totals: Record<string, number>;
  timings_s: Record<string, number>;
}

export interface Citation {
  citation_id: string;
  tag: string;
  chunk_id: string;
  doc: string;
  page: number | null;
  section: string | null;
  /** First ~300 characters of the chunk. The full text comes from GET /api/chunks/{id}. */
  snippet: string;
}

/** One engine's result inside POST /api/chat and the SSE `result` event. */
export interface ChatResult {
  engine: "standard" | "hyde" | "graph";
  run_id: string;
  answer: string;
  citations: Citation[];
  /** Non-empty when evidence is missing/insufficient (explicit gap disclosure, unverified answer...). */
  gaps: string[];
  /** e.g. "removed citation ..." when the model cited something it was not given. */
  citation_warnings: string[];
  retrieved: { chunk_id: string; rank: number; score: number; source: string; doc: string | null; page: number | null; section: string | null }[];
  linked_entities: string[];
  timings: Record<string, number>;
  timings_note: string;
  errors: string[];
  /** The settings this run actually used (global toggles + per-request overrides + KG selection). */
  effective: { selection_applied: boolean };
}

/** SSE `node` event of a chat run. */
export interface NodeEvent {
  node: string;
  engine: string;
  status: "started" | "ok" | "skipped" | "error";
  duration_ms?: number;
  error?: string;
}

/** One entity in GET /api/graph. */
export interface GraphNodeData {
  id: string;
  label: string;
  type: string;
  aliases: string[];
  /** Number of relations (in + out) among the exported nodes. */
  degree: number;
  doc_ids: string[];
  chunk_count: number;
  community: number;
  practice_areas: string[];
}
/** One relation in GET /api/graph. */
export interface GraphLinkData {
  id: string;
  source: string;
  target: string;
  predicate: string;
  confidence: number;
  evidence_chunk_ids: string[];
}
export interface GraphPayload {
  nodes: GraphNodeData[];
  links: GraphLinkData[];
  truncated: boolean;
  stats: Record<string, unknown>;
  selection: { node_ids: string[]; edge_ids: string[]; apply_to_retrieval: boolean };
}

/** GET /api/workflow */
export interface WorkflowNodeDef {
  id: string;
  label: string;
  kind: "retrieval" | "fusion" | "rerank" | "control" | "generation";
  enabled: boolean;
}
export interface WorkflowEdgeDef {
  id: string;
  source: string;
  target: string;
  /** a conditional edge (evidence_check -> expand_hop / synthesize) */
  conditional: boolean;
  /** false: the backend cannot cut this edge; switch its nodes off instead */
  toggleable: boolean;
  enabled: boolean;
}
export interface EngineTopology {
  engine: "standard" | "hyde" | "graph";
  entry: string;
  /** true when the DAG contains the extra-hop cycle */
  cycle: boolean;
  nodes: WorkflowNodeDef[];
  edges: WorkflowEdgeDef[];
}
export interface WorkflowResponse {
  engines: Partial<Record<"standard" | "hyde" | "graph", EngineTopology>>;
  toggles: { nodes: Record<string, boolean>; edges: Record<string, boolean> };
}

/** One execution of a node, from the SSE `node` events (a node can run several times in the hop cycle). */
export interface NodeRunEvent extends NodeEvent {
  ts?: string;
  enabled?: boolean;
  input?: Record<string, unknown>;
  output?: Record<string, unknown>;
}

/** GET /api/eval/questions */
export interface GoldQuestionRef {
  qid: string;
  question: string;
  practice_area: string;
  type: string;
}

/** POST /api/workflow/compare, SSE `result` event: one configuration's run. */
export interface CompareKpis {
  recall: number | null;
  recall_candidates?: number | null;
  faithfulness: number | null;
  faithfulness_strict?: number | null;
  citation_validity: number | null;
  er_link_f1: number | null;
  er_triple_coverage: number | null;
}
export interface CompareContextChunk {
  chunk_id: string;
  rank: number;
  doc: string | null;
  page: number | null;
  section: string | null;
  snippet: string;
}
export interface CompareRow {
  phase: "current" | "all_on";
  disabled: { nodes: string[]; edges: string[] };
  answer: string;
  gaps: string[];
  citations: { citation_id: string; tag: string; chunk_id: string; doc: string; page: number | null; section: string | null; snippet: string }[];
  citation_warnings: string[];
  context: CompareContextChunk[];
  timings: Record<string, number>;
  errors: string[];
  linked_entities: string[];
  iterations: number;
  kpis: CompareKpis;
  nodes: { node: string; status: string; ms: number }[];
}
export interface CompareDone {
  identical: boolean;
  engine: string;
  qid: string | null;
  practice_area: string;
  scored_faithfulness: boolean;
  judge: string | null;
}

// ------------------------------------------------------------- Tab 4: hyperparameters + KPIs
export type HpKey = "chunk_size" | "chunk_overlap" | "hyde_n" | "graph_hops_k" | "rrf_alpha";
export interface ChunkSettings {
  chunk_size: number;
  chunk_overlap: number;
}
/** GET/PUT /api/hyperparams */
export interface HyperparamsResponse extends ChunkSettings {
  hyde_n: number;
  graph_hops_k: number;
  rrf_alpha: number;
  top_k: number;
  rerank_top_n: number;
  rerank_mode: string;
  max_iterations: number;
  min_evidence_chunks: number;
  /** the chunk settings differ from the ones the index was built with */
  reindex_required: boolean;
  indexed_with: ChunkSettings | null;
  /** none: empty index; ok: one setting; mixed: documents chunked differently; unknown: built before settings were recorded */
  index_state: { state: "none" | "ok" | "mixed" | "unknown"; chunks: number; unknown_chunks: number; values: ChunkSettings[] };
  defaults: Record<HpKey, number>;
  ranges: Record<HpKey, { min: number | null; max: number | null }>;
}

export interface LatencyStat {
  n: number;
  mean: number;
  p50: number;
  p95: number;
  min: number;
  max: number;
}
export interface MeanN {
  mean: number;
  n: number;
}
export interface EngineKpis {
  chat_runs: number;
  latency: { n: number; total: LatencyStat | null; buckets: Record<string, LatencyStat>; share: Record<string, number> } | null;
  citation_validity: number | null;
  gap_rate: number | null;
  mean_iterations: number | null;
  series: {
    latency: { ts: string; total_ms: number | null; retrieval_ms: number | null; graph_traversal_ms: number | null; llm_ms: number | null; other_ms: number | null }[];
    benchmark: Record<"recall" | "faithfulness" | "er_link_f1", { qid: string; value: number | null }[]> | null;
  };
  benchmark: { recall: MeanN | null; faithfulness: MeanN | null; er_link_f1: MeanN | null; er_triple_coverage: MeanN | null; n_questions: number } | null;
}
export interface KpisResponse {
  engines: Partial<Record<"standard" | "hyde" | "graph", EngineKpis>>;
  history_runs: number;
  benchmark_run: {
    run_id: string;
    created_at: string;
    llm_mode: "llm" | "offline";
    n_questions: number;
    graph_build_er: {
      entity_resolution_accuracy: number | null;
      links_correct: number;
      links_total: number;
      triple_recall: number | null;
      correct_triples: number;
      gold_triples: number;
      triple_precision: number | null;
      triple_f1: number | null;
    };
  } | null;
}
