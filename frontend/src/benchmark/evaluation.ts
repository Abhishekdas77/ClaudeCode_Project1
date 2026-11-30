import { boxStats, ci95, mean, quantile, type BoxStats } from "./stats";
import { ENGINE_IDS, QUESTION_TYPES, type BenchRow, type BenchRun, type EngineId, type QuestionType, type ReferenceExpectations } from "./types";

export const ENGINE_LABEL: Record<EngineId, string> = { standard: "Standard RAG", hyde: "HyDE RAG", graph: "Graph RAG" };
export const TYPE_LABEL: Record<QuestionType, string> = { simple_keyword: "Simple keyword queries", multi_hop: "Multi-hop relational queries", vocab_mismatch: "Domain vocabulary mismatch" };
/** Hallucination risk = share of answer claims the judge did NOT find supported (1 - faithfulness). Bands are a presentation choice. */
export const RISK_BANDS = { lowMax: 0.1, mediumMax: 0.25 } as const;
/** Measured/reference ratios beyond these count as slower/faster than the reference (a presentation choice, shown in the UI). */
export const REFERENCE_TOLERANCE = { slowerAbove: 1.25, fasterBelow: 0.8 } as const;
const EPS = 1e-9;

export interface MetricStat {
  n: number;
  mean: number | null;
  /** 95% confidence interval of the mean over questions (null below 2 values) */
  ci: [number, number] | null;
  values: number[];
}
/** An interval from fewer than this many questions is mathematically valid but says nothing (a t-interval on 2 points spans 12x the data), so none is shown and no lead can be "clear". */
export const MIN_N_FOR_CI = 3;
export const stat = (xs: readonly (number | null | undefined)[], bounds?: [number, number]): MetricStat => {
  const values = xs.filter((x): x is number => typeof x === "number" && Number.isFinite(x));
  let ci = values.length >= MIN_N_FOR_CI ? ci95(values) : null;
  if (ci && bounds) ci = [Math.max(bounds[0], ci[0]), Math.min(bounds[1], ci[1])]; // a ratio cannot be below 0% or above 100%
  return { n: values.length, mean: mean(values), ci, values };
};
const ratio = (xs: readonly (number | null | undefined)[]) => stat(xs, [0, 1]);

export type Band = "low" | "medium" | "high";
export interface EngineEval {
  engine: EngineId;
  rows: number;
  failed: number;
  recall: MetricStat;
  faithfulness: MetricStat;
  citationValidity: MetricStat;
  erLinkF1: MetricStat;
  erTripleCoverage: MetricStat;
  byType: Record<QuestionType, { questions: number; recall: MetricStat; faithfulness: MetricStat }>;
  latency: { total: MetricStat; p50: number | null; p95: number | null; box: BoxStats | null; buckets: { retrieval: number | null; graph: number | null; llm: number | null; other: number | null } };
  /** null when faithfulness was not measured by a real judge */
  risk: { value: number; band: Band } | null;
}

export interface Winner {
  direction: "higher" | "lower";
  /** all engines sharing the best mean (more than one = a tie) */
  best: EngineId[];
  /** a single best engine whose 95% interval does not overlap the runner-up's */
  clear: boolean;
  /** best minus runner-up (absolute) */
  margin: number | null;
  values: Partial<Record<EngineId, number>>;
}
export function pickWinner(stats: Partial<Record<EngineId, MetricStat>>, direction: "higher" | "lower"): Winner | null {
  const have = (Object.entries(stats) as [EngineId, MetricStat][]).filter(([, s]) => s.mean !== null);
  if (have.length < 2) return null; // nothing to compare against
  const sorted = [...have].sort((a, b) => (direction === "higher" ? b[1].mean! - a[1].mean! : a[1].mean! - b[1].mean!));
  const top = sorted[0]![1].mean!;
  const best = sorted.filter(([, s]) => Math.abs(s.mean! - top) < EPS).map(([e]) => e);
  const second = sorted.find(([e]) => !best.includes(e));
  let clear = false;
  if (best.length === 1 && second) {
    const a = sorted[0]![1].ci, b = second[1].ci;
    clear = !!a && !!b && (direction === "higher" ? a[0] > b[1] : a[1] < b[0]);
  }
  return { direction, best, clear, margin: second ? Math.abs(top - second[1].mean!) : null, values: Object.fromEntries(have.map(([e, s]) => [e, s.mean!])) };
}

export interface MatrixRow {
  id: QuestionType | "latency" | "risk" | "usecase";
  label: string;
  /** which measured quantity the cells show */
  metric: string;
  cells: Partial<Record<EngineId, { stat: MetricStat | null; secondary?: { label: string; stat: MetricStat }; text?: string[]; band?: Band }>>;
  winner: Winner | null;
  /** why the row has no numbers (shown instead of placeholders) */
  unavailable?: string;
}
export interface ReferenceRow {
  engine: EngineId;
  referenceMs: number | null;
  measuredMs: number | null;
  ratio: number | null;
  verdict: "close" | "slower" | "faster" | null;
}
export interface ReferenceComparison {
  /** false for an offline run: its latency contains no real LLM time, so it cannot be compared with the expectations */
  comparable: boolean;
  rows: ReferenceRow[];
  referenceOrder: EngineId[];
  measuredOrder: EngineId[];
  sameOrder: boolean | null;
  source: string | null;
  note: string | null;
}
export interface Evaluation {
  runId: string;
  mode: "llm" | "offline";
  engines: EngineId[];
  questions: number;
  perEngine: Record<EngineId, EngineEval>;
  matrix: MatrixRow[];
  reference: ReferenceComparison | null;
  useCases: Partial<Record<EngineId, { wins: string[]; text: string }>>;
  verdict: { headline: string; bullets: string[]; caveats: string[] };
}

const isOk = (r: BenchRow) => !r.error && !!r.timings;
const total = (r: BenchRow) => r.timings?.total_ms;

function engineEval(run: BenchRun, engine: EngineId): EngineEval {
  const all = run.results.filter((r) => r.engine === engine), rows = all.filter(isOk);
  const tot = rows.map(total).filter((x): x is number => typeof x === "number").sort((a, b) => a - b);
  const bucket = (k: string) => mean(rows.map((r) => r.timings?.[k]).filter((x): x is number => typeof x === "number"));
  const faith = ratio(rows.map((r) => r.faithfulness));
  const byType = Object.fromEntries(QUESTION_TYPES.map((t) => {
    const rs = rows.filter((r) => r.type === t);
    return [t, { questions: rs.length, recall: ratio(rs.map((r) => r.recall)), faithfulness: ratio(rs.map((r) => r.faithfulness)) }];
  })) as EngineEval["byType"];
  const risk = run.config.llm_mode === "llm" && faith.mean !== null ? (() => { const v = 1 - faith.mean; return { value: v, band: (v <= RISK_BANDS.lowMax ? "low" : v <= RISK_BANDS.mediumMax ? "medium" : "high") as Band }; })() : null;
  return {
    engine, rows: rows.length, failed: all.length - rows.length,
    recall: ratio(rows.map((r) => r.recall)), faithfulness: faith, citationValidity: ratio(rows.map((r) => r.citation_validity)),
    erLinkF1: ratio(rows.map((r) => r.er_link_f1)), erTripleCoverage: ratio(rows.map((r) => r.er_triple_coverage)), byType,
    latency: { total: stat(tot), p50: quantile(tot, 0.5), p95: quantile(tot, 0.95), box: boxStats(tot), buckets: { retrieval: bucket("retrieval_ms"), graph: bucket("graph_traversal_ms"), llm: bucket("llm_ms"), other: bucket("other_ms") } },
    risk,
  };
}

const USE_CASE: Record<string, string> = {
  simple_keyword: "fast keyword / clause lookup",
  multi_hop: "relational, cross-document questions (amendments, clause chains)",
  vocab_mismatch: "questions phrased differently from the documents",
  latency: "latency-sensitive, interactive use",
  risk: "compliance-critical answers (lowest hallucination risk)",
};

function compareToReference(engines: EngineId[], pe: Record<EngineId, EngineEval>, ref: ReferenceExpectations | null, comparable: boolean): ReferenceComparison | null {
  if (!ref) return null;
  const rows: ReferenceRow[] = engines.map((engine) => {
    const referenceMs = ref.latency_ms[engine] ?? null, measuredMs = pe[engine].latency.total.mean;
    const ratio = referenceMs && measuredMs !== null ? measuredMs / referenceMs : null;
    return { engine, referenceMs, measuredMs, ratio, verdict: ratio === null || !comparable ? null : ratio > REFERENCE_TOLERANCE.slowerAbove ? "slower" : ratio < REFERENCE_TOLERANCE.fasterBelow ? "faster" : "close" };
  });
  const both = rows.filter((r) => r.referenceMs !== null && r.measuredMs !== null);
  const order = (key: "referenceMs" | "measuredMs") => [...both].sort((a, b) => a[key]! - b[key]!).map((r) => r.engine);
  const referenceOrder = order("referenceMs"), measuredOrder = order("measuredMs");
  return { comparable, rows, referenceOrder, measuredOrder, sameOrder: comparable && both.length >= 2 ? referenceOrder.join() === measuredOrder.join() : null, source: ref.source, note: ref.note };
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const secs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const names = (es: EngineId[]) => (es.length < 2 ? es.map((e) => ENGINE_LABEL[e]).join("") : `${es.slice(0, -1).map((e) => ENGINE_LABEL[e]).join(", ")} and ${ENGINE_LABEL[es.at(-1)!]}`);

/** Turn a benchmark run (and the reference expectations) into everything the tab, the charts and the exports show. */
export function buildEvaluation(run: BenchRun, reference: ReferenceExpectations | null): Evaluation {
  const engines = ENGINE_IDS.filter((e) => run.config.engines.includes(e) || run.results.some((r) => r.engine === e));
  const perEngine = Object.fromEntries(engines.map((e) => [e, engineEval(run, e)])) as Record<EngineId, EngineEval>;
  const offline = run.config.llm_mode === "offline";
  const pick = (f: (e: EngineEval) => MetricStat | null) => Object.fromEntries(engines.flatMap((e) => { const s = f(perEngine[e]); return s ? [[e, s]] : []; })) as Partial<Record<EngineId, MetricStat>>;

  const matrix: MatrixRow[] = QUESTION_TYPES.map((t) => {
    const qn = Math.max(0, ...engines.map((e) => perEngine[e].byType[t].questions));
    return {
      id: t, label: TYPE_LABEL[t], metric: "Retrieval context recall",
      cells: Object.fromEntries(engines.map((e) => [e, { stat: perEngine[e].byType[t].recall, secondary: offline ? undefined : { label: "faithfulness", stat: perEngine[e].byType[t].faithfulness } }])),
      winner: pickWinner(pick((e) => e.byType[t].recall), "higher"),
      unavailable: qn === 0 ? "No question of this type in the run" : undefined,
    };
  });
  matrix.push({
    id: "latency", label: "Average latency", metric: "End-to-end latency (mean per question)",
    cells: Object.fromEntries(engines.map((e) => [e, { stat: perEngine[e].latency.total }])),
    winner: pickWinner(pick((e) => e.latency.total), "lower"),
  });
  const riskStats = Object.fromEntries(engines.flatMap((e) => perEngine[e].risk ? [[e, { n: perEngine[e].faithfulness.n, mean: perEngine[e].risk!.value, ci: perEngine[e].faithfulness.ci ? ([1 - perEngine[e].faithfulness.ci![1], 1 - perEngine[e].faithfulness.ci![0]] as [number, number]) : null, values: perEngine[e].faithfulness.values.map((v) => 1 - v) }]] : [])) as Partial<Record<EngineId, MetricStat>>;
  matrix.push({
    id: "risk", label: "Hallucination risk", metric: "1 - measured faithfulness (claims not supported by their cited chunk)",
    cells: Object.fromEntries(engines.map((e) => [e, { stat: riskStats[e] ?? null, band: perEngine[e].risk?.band, secondary: { label: "faithfulness", stat: perEngine[e].faithfulness } }])),
    winner: pickWinner(riskStats, "lower"),
    unavailable: offline ? "Not measured: this run used an offline proxy judge, not an LLM, so its faithfulness says nothing about hallucination" : Object.keys(riskStats).length === 0 ? "No answer had claims to judge" : undefined,
  });

  const comparedRows = matrix.filter((r) => r.winner && !r.unavailable);
  // a row where every compared engine ties separates nobody: it is "no difference", not a win for all of them
  const winRows = comparedRows.filter((r) => r.winner!.best.length < Object.keys(r.winner!.values).length);
  const wins: Record<EngineId, string[]> = { standard: [], hyde: [], graph: [] };
  for (const r of winRows) for (const e of r.winner!.best) wins[e].push(r.id);
  const useCases: Evaluation["useCases"] = Object.fromEntries(engines.map((e) => {
    const w = wins[e];
    return [e, { wins: w, text: w.length ? `Best here for: ${w.map((id) => USE_CASE[id]).join("; ")}.` : "No row won in this run: no distinct advantage was measured." }];
  }));
  matrix.push({ id: "usecase", label: "Best enterprise use case", metric: "derived from the rows each engine won", cells: Object.fromEntries(engines.map((e) => [e, { stat: null, text: [useCases[e]!.text] }])), winner: null });

  const ref = compareToReference(engines, perEngine, reference, !offline);
  return { runId: run.run_id, mode: run.config.llm_mode, engines, questions: run.config.n_questions, perEngine, matrix, reference: ref, useCases, verdict: buildVerdict({ run, engines, perEngine, matrix, comparedRows, winRows, wins, ref }) };
}

function buildVerdict(c: { run: BenchRun; engines: EngineId[]; perEngine: Record<EngineId, EngineEval>; matrix: MatrixRow[]; comparedRows: MatrixRow[]; winRows: MatrixRow[]; wins: Record<EngineId, string[]>; ref: ReferenceComparison | null }): Evaluation["verdict"] {
  const { run, engines, perEngine, matrix, comparedRows, winRows, wins, ref } = c;
  const bullets: string[] = [], caveats: string[] = [];
  const counts = engines.map((e) => [e, wins[e].length] as const).sort((a, b) => b[1] - a[1]);
  const top = counts[0]!, tied = counts.filter(([, n]) => n === top[1]);
  const clearN = winRows.filter((r) => r.winner!.clear).length;
  const same = comparedRows.length - winRows.length;
  const sameNote = same ? ` The engines did not differ on ${same} row${same === 1 ? "" : "s"}.` : "";
  const clearNote = `The lead is clear beyond statistical uncertainty on ${clearN} of ${winRows.length}.`;
  const headline = comparedRows.length === 0 ? "Not enough data to rank the engines in this run."
    : winRows.length === 0 ? `The engines did not differ on any of the ${comparedRows.length} compared rows.`
    : tied.length === 1 && top[1] > 0 ? `${ENGINE_LABEL[top[0]]} led on ${top[1]} of the ${winRows.length} rows where the engines differed. ${clearNote}${sameNote}`
    : `No engine led across the board: of the ${winRows.length} rows where the engines differed, wins were split (${counts.map(([e, n]) => `${ENGINE_LABEL[e]} ${n}`).join(", ")}). ${clearNote}${sameNote}`;

  for (const r of matrix.filter((m) => (QUESTION_TYPES as readonly string[]).includes(m.id) && !m.unavailable)) {
    if (!r.winner) { bullets.push(`${r.label}: not enough measured values to compare.`); continue; }
    const w = r.winner, v = (e: EngineId) => pct(w.values[e]!);
    const rest = engines.filter((e) => !w.best.includes(e) && w.values[e] !== undefined).map((e) => `${ENGINE_LABEL[e]} ${v(e)}`).join(", ");
    bullets.push(`${r.label}: ${w.best.length > 1 ? `${names(w.best)} tied at ${v(w.best[0]!)} recall${w.best.length === engines.length ? " (no difference between the engines)" : ""}` : `${ENGINE_LABEL[w.best[0]!]} had the highest recall (${v(w.best[0]!)})`}${rest ? `; ${rest}` : ""}. ${w.best.length > 1 ? "" : w.clear ? "The lead is clear beyond the uncertainty." : Object.keys(w.values).some((e) => !r.cells[e as EngineId]?.stat?.ci) ? "Too few questions to establish this lead." : "The intervals overlap, so this lead is not established."}`.trim());
  }
  const multi = matrix.find((m) => m.id === "multi_hop")!;
  if (multi.winner && !multi.unavailable && engines.includes("graph"))
    bullets.push(multi.winner.best.includes("graph") ? `Graph RAG ${multi.winner.best.length > 1 ? "shares the lead" : "leads"} on multi-hop questions in this run.` : `Graph RAG did NOT lead on multi-hop questions in this run (${names(multi.winner.best)} did).`);

  const lat = matrix.find((m) => m.id === "latency")!;
  if (lat.winner) bullets.push(`Latency: ${ENGINE_LABEL[lat.winner.best[0]!]} was fastest (${secs(lat.winner.values[lat.winner.best[0]!]!)}); ${engines.filter((e) => e !== lat.winner!.best[0]).map((e) => `${ENGINE_LABEL[e]} ${secs(perEngine[e].latency.total.mean ?? 0)}`).join(", ")}.`);
  if (ref && !ref.comparable) bullets.push("Latency against the reference expectations: not comparable. This offline run has no real LLM time in its latency, while the expectations include it.");
  else if (ref && ref.sameOrder !== null) {
    const sl = ref.rows.filter((r) => r.verdict === "slower").map((r) => r.engine), fa = ref.rows.filter((r) => r.verdict === "faster").map((r) => r.engine);
    bullets.push(`Against the reference expectations: ${ref.sameOrder ? "the measured speed ordering matches" : `the measured ordering (${ref.measuredOrder.map((e) => ENGINE_LABEL[e]).join(" < ")}) differs from`} the expected one (${ref.referenceOrder.map((e) => ENGINE_LABEL[e]).join(" < ")}); ${sl.length ? `${names(sl)} measured slower than expected` : "no engine measured slower than expected"}${fa.length ? `, ${names(fa)} faster` : ""}. The reference is an expectation, not a measurement: a different value here reflects this machine, model and network.`);
  }
  const risk = matrix.find((m) => m.id === "risk")!;
  if (risk.winner && !risk.unavailable) bullets.push(`Hallucination risk (1 - faithfulness): ${ENGINE_LABEL[risk.winner.best[0]!]} lowest at ${pct(risk.winner.values[risk.winner.best[0]!]!)}; ${engines.filter((e) => !risk.winner!.best.includes(e) && risk.winner!.values[e] !== undefined).map((e) => `${ENGINE_LABEL[e]} ${pct(risk.winner!.values[e]!)}`).join(", ")}.`);

  if (run.config.llm_mode === "offline") caveats.push("Offline run: answers came from an extractive stand-in and faithfulness from a lexical proxy. Only retrieval recall, entity-relation numbers and latency of the retrieval side say anything about the engines.");
  caveats.push(`${run.config.n_questions} question${run.config.n_questions === 1 ? "" : "s"} per engine${run.config.n_questions < 20 ? ": a small sample, so differences of a few points are within noise" : ""}.`);
  const small = QUESTION_TYPES.filter((t) => Math.max(0, ...engines.map((e) => perEngine[e].byType[t].questions)) > 0 && Math.max(...engines.map((e) => perEngine[e].byType[t].questions)) < 5);
  if (small.length) caveats.push(`Fewer than 5 questions for: ${small.map((t) => TYPE_LABEL[t]).join(", ")}.`);
  if (run.config.concurrency > 1) caveats.push(`Questions ran ${run.config.concurrency} at a time, so latencies include contention.`);
  if (run.config.warmup === 0) caveats.push("No warm-up questions were discarded: cold model loads are inside the latency numbers.");
  const failed = engines.reduce((a, e) => a + perEngine[e].failed, 0);
  if (failed) caveats.push(`${failed} question run${failed === 1 ? "" : "s"} failed and ${failed === 1 ? "is" : "are"} excluded from the averages.`);
  caveats.push("Entity-relation accuracy exists only for the Graph engine, so it is not part of the cross-engine ranking.");
  return { headline, bullets, caveats };
}
