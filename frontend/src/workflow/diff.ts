import type { CompareContextChunk, CompareKpis, CompareRow } from "../api/responses";

// ------------------------------------------------------------------- answer text
export type DiffOp = "eq" | "del" | "ins";
export interface DiffSegment {
  op: DiffOp;
  text: string;
}
const MAX_CELLS = 4_000_000; // beyond this a word-level LCS gets slow: fall back to "everything differs"

/** Word-level diff (LCS). `del` = only in A (current), `ins` = only in B (all-on). Whitespace is kept with the words. */
export function wordDiff(a: string, b: string): DiffSegment[] {
  const A = a.match(/\S+\s*/g) ?? [], B = b.match(/\S+\s*/g) ?? [];
  const key = (w: string) => w.trim();
  if (A.length * B.length > MAX_CELLS) return [...(a ? [{ op: "del" as const, text: a }] : []), ...(b ? [{ op: "ins" as const, text: b }] : [])];
  const n = A.length, m = B.length;
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--) dp[i]![j] = key(A[i]!) === key(B[j]!) ? dp[i + 1]![j + 1]! + 1 : Math.max(dp[i + 1]![j]!, dp[i]![j + 1]!);
  const raw: DiffSegment[] = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (key(A[i]!) === key(B[j]!)) raw.push({ op: "eq", text: B[j++]! }), i++;
    else if (dp[i + 1]![j]! >= dp[i]![j + 1]!) raw.push({ op: "del", text: A[i++]! });
    else raw.push({ op: "ins", text: B[j++]! });
  }
  while (i < n) raw.push({ op: "del", text: A[i++]! });
  while (j < m) raw.push({ op: "ins", text: B[j++]! });
  const merged: DiffSegment[] = [];
  for (const s of raw) {
    const last = merged.at(-1);
    if (last && last.op === s.op) last.text += s.text;
    else merged.push({ ...s });
  }
  return merged;
}

/** Share of words the two answers have in common (1 = identical wording). */
export function wordSimilarity(a: string, b: string): number {
  const segs = wordDiff(a, b);
  const words = (op: DiffOp) => segs.filter((s) => s.op === op).reduce((n, s) => n + (s.text.match(/\S+/g)?.length ?? 0), 0);
  const eq = words("eq"), total = eq + words("del") + words("ins");
  return total ? eq / total : 1;
}

// --------------------------------------------------------------- retrieved chunks
export interface ChunkDiffRow {
  chunk: CompareContextChunk;
  rankA: number | null;
  rankB: number | null;
  status: "shared" | "only_current" | "only_all_on";
}
export interface ChunkDiff {
  rows: ChunkDiffRow[];
  shared: number;
  onlyCurrent: number;
  onlyAllOn: number;
  /** |A ∩ B| / |A ∪ B|, null when both are empty */
  jaccard: number | null;
}

/** Compare the context chunks sent to the LLM: shared ones first (by all-on rank), then the exclusive ones. */
export function diffChunks(current: readonly CompareContextChunk[], allOn: readonly CompareContextChunk[]): ChunkDiff {
  const a = new Map(current.map((c) => [c.chunk_id, c])), b = new Map(allOn.map((c) => [c.chunk_id, c]));
  const rows: ChunkDiffRow[] = [];
  for (const [id, c] of b) rows.push({ chunk: c, rankA: a.get(id)?.rank ?? null, rankB: c.rank, status: a.has(id) ? "shared" : "only_all_on" });
  for (const [id, c] of a) if (!b.has(id)) rows.push({ chunk: c, rankA: c.rank, rankB: null, status: "only_current" });
  const order = { shared: 0, only_all_on: 1, only_current: 2 } as const;
  rows.sort((x, y) => order[x.status] - order[y.status] || (x.rankB ?? x.rankA ?? 0) - (y.rankB ?? y.rankA ?? 0));
  const shared = rows.filter((r) => r.status === "shared").length;
  const union = rows.length;
  return { rows, shared, onlyCurrent: rows.filter((r) => r.status === "only_current").length, onlyAllOn: rows.filter((r) => r.status === "only_all_on").length, jaccard: union ? shared / union : null };
}

// ------------------------------------------------------------- latency and KPIs
export interface MetricRow {
  key: string;
  label: string;
  a: number | null;
  b: number | null;
  /** b - a, null when either side was not measured */
  delta: number | null;
  /** (b - a) / a, null when a is 0 or missing */
  pct: number | null;
  unit: "ms" | "ratio" | "count";
  /** why a value is missing (shown instead of an invented number) */
  missing?: string;
}
const row = (key: string, label: string, a: number | null | undefined, b: number | null | undefined, unit: MetricRow["unit"], missing?: string): MetricRow => {
  const x = a ?? null, y = b ?? null;
  return { key, label, a: x, b: y, delta: x !== null && y !== null ? y - x : null, pct: x !== null && y !== null && x !== 0 ? (y - x) / x : null, unit, missing };
};

export function latencyRows(a: CompareRow, b: CompareRow): MetricRow[] {
  const t = (r: CompareRow, k: string) => (typeof r.timings[k] === "number" ? r.timings[k]! : null);
  return [["retrieval_ms", "Retrieval"], ["graph_traversal_ms", "Graph traversal"], ["llm_ms", "LLM"], ["other_ms", "Other"], ["total_ms", "Total"]]
    .map(([k, label]) => row(k!, label!, t(a, k!), t(b, k!), "ms"));
}

export function kpiRows(a: CompareRow, b: CompareRow, ctx: { gold: boolean; scored: boolean; engine: string }): MetricRow[] {
  const k = (r: CompareRow, key: keyof CompareKpis) => r.kpis[key] ?? null;
  const needGold = ctx.gold ? undefined : "needs a gold question (pick one in the list)";
  const erNote = !ctx.gold ? needGold : ctx.engine !== "graph" ? "graph engine only" : "no gold entity links for this question";
  const needScore = ctx.scored ? undefined : "tick “Score faithfulness” to measure it (extra LLM calls)";
  return [
    row("recall", "Retrieval context recall", k(a, "recall"), k(b, "recall"), "ratio", needGold),
    row("faithfulness", "Faithfulness", k(a, "faithfulness"), k(b, "faithfulness"), "ratio", needScore),
    row("citation_validity", "Citation validity", k(a, "citation_validity"), k(b, "citation_validity"), "ratio"),
    row("er_link_f1", "Entity linking F1", k(a, "er_link_f1"), k(b, "er_link_f1"), "ratio", erNote),
    row("er_triple_coverage", "Relation coverage", k(a, "er_triple_coverage"), k(b, "er_triple_coverage"), "ratio", erNote),
    row("context", "Context chunks", a.context.length, b.context.length, "count"),
    row("citations", "Valid citations", a.citations.length, b.citations.length, "count"),
    row("entities", "Linked entities", a.linked_entities.length, b.linked_entities.length, "count"),
    row("iterations", "Extra hops taken", a.iterations, b.iterations, "count"),
    row("gaps", "Evidence-gap notes", a.gaps.length, b.gaps.length, "count"),
  ];
}

/** Human summary of what differs between the two configurations. */
export function configDiff(a: CompareRow, b: CompareRow): { nodes: string[]; edges: string[] } {
  const onlyOff = (x: string[], y: string[]) => x.filter((v) => !y.includes(v));
  return { nodes: onlyOff(a.disabled.nodes, b.disabled.nodes), edges: onlyOff(a.disabled.edges, b.disabled.edges) };
}
