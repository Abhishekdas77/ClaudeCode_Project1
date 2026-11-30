export const ENGINE_IDS = ["standard", "hyde", "graph"] as const;
export type EngineId = (typeof ENGINE_IDS)[number];
export const QUESTION_TYPES = ["simple_keyword", "multi_hop", "vocab_mismatch"] as const;
export type QuestionType = (typeof QUESTION_TYPES)[number];
export const AREA_IDS = ["tax", "grc", "deal"] as const;

export interface BenchClaim {
  claim: string;
  tags: string[];
  chunk_ids: string[];
  verdict: "supported" | "partial" | "unsupported" | "uncited" | string;
  reason?: string;
}
export interface BenchDetail {
  answer: string;
  gaps: string[];
  citations: { citation_id: string; chunk_id: string; doc: string; page: number | null; section: string | null; tag: string; quote: string | null }[];
  citation_warnings: string[];
  errors: string[];
  context: { chunk_id: string; doc: string; page: number | null; section: string | null }[];
  recall: { value: number | null; found: number; total: number; facts: { doc: string; section: string | null; found: boolean; match: string | null }[] };
  faithfulness: { value: number | null; strict: number | null; n_claims: number; supported: number; partial: number; unsupported: number; uncited: number; judge_errors?: number; claims: BenchClaim[]; judge?: string };
  linked_entities: string[];
  iterations: number;
  nodes: { node: string; status: string; ms: number }[];
}
/** One (question, engine) result row of a benchmark run. Metrics are absent/null when they could not be measured. */
export interface BenchRow {
  qid: string;
  type: QuestionType | string;
  area: string;
  engine: EngineId;
  question: string;
  recall?: number | null;
  recall_candidates?: number | null;
  faithfulness?: number | null;
  faithfulness_strict?: number | null;
  citation_validity?: number | null;
  uncited_rate?: number | null;
  er_link_f1?: number | null;
  er_triple_coverage?: number | null;
  timings?: Record<string, number>;
  error?: string;
  detail?: BenchDetail;
}
export interface BenchRun {
  run_id: string;
  created_at: string;
  duration_s?: number;
  config: {
    engines: EngineId[];
    n_questions: number;
    qids: string[];
    limit?: number | null;
    concurrency: number;
    warmup: number;
    rerank_mode: string;
    llm_mode: "llm" | "offline";
    judge: string;
    hyperparams: Record<string, number>;
    gold_questions_total?: number;
    git_commit?: string | null;
  };
  graph_build_er: { entity_resolution_accuracy: number | null; links_correct: number; links_total: number; triple_recall: number | null; correct_triples: number; gold_triples: number; triple_precision: number | null; triple_f1: number | null } | null;
  results: BenchRow[];
}
export interface RunSummary {
  run_id: string;
  created_at: string;
  duration_s: number | null;
  n_questions: number;
  engines: EngineId[];
  llm_mode: "llm" | "offline";
  judge: string | null;
  rerank_mode: string | null;
  areas: string[];
  types: string[];
}
/** docs/reference_expectations.yaml via GET /benchmark/reference: expectations, never results. */
export interface ReferenceExpectations {
  kind: "reference_expectation";
  source: string | null;
  note: string | null;
  latency_ms: Partial<Record<EngineId, number>>;
}
