import { describe, expect, it } from "vitest";
import { buildEvaluation, pickWinner, stat, type MetricStat } from "./evaluation";
import type { BenchRow, BenchRun, EngineId, QuestionType, ReferenceExpectations } from "./types";

const REF: ReferenceExpectations = { kind: "reference_expectation", source: "PDF", note: "n", latency_ms: { standard: 450, hyde: 1200, graph: 850 } };
const QS: [string, QuestionType][] = [["S1", "simple_keyword"], ["S2", "simple_keyword"], ["M1", "multi_hop"], ["M2", "multi_hop"], ["V1", "vocab_mismatch"], ["V2", "vocab_mismatch"]];
// hand-computable data: [S1, S2, M1, M2, V1, V2]
const DATA: Record<EngineId, { recall: number[]; faith: number[]; ms: number[] }> = {
  standard: { recall: [1, 1, 0.4, 0.6, 0, 0.2], faith: [1, 1, 1, 1, 1, 1], ms: [100, 200, 300, 400, 500, 600] }, // mean 350
  hyde: { recall: [1, 1, 0.4, 0.6, 0.6, 0.8], faith: [0.9, 0.9, 0.9, 0.9, 0.9, 0.9], ms: [1000, 1100, 1200, 1300, 1400, 1500] }, // mean 1250
  graph: { recall: [1, 0.8, 0.9, 1, 0.5, 0.7], faith: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7], ms: [600, 700, 800, 800, 900, 1000] }, // mean 800
};
function mkRun(over: { data?: typeof DATA; mode?: "llm" | "offline"; engines?: EngineId[]; questions?: [string, QuestionType][]; extra?: Partial<BenchRow>[]; concurrency?: number; warmup?: number } = {}): BenchRun {
  const data = over.data ?? DATA, engines = over.engines ?? (["standard", "hyde", "graph"] as EngineId[]), qs = over.questions ?? QS;
  const results: BenchRow[] = engines.flatMap((engine) => qs.map(([qid, type]) => {
    const i = QS.findIndex(([q]) => q === qid);
    return { qid, type, area: "tax", engine, question: `q ${qid}`, recall: data[engine].recall[i]!, faithfulness: data[engine].faith[i]!, citation_validity: 1, er_link_f1: engine === "graph" ? 0.5 : null, er_triple_coverage: null,
      timings: { total_ms: data[engine].ms[i]!, retrieval_ms: 10, graph_traversal_ms: engine === "graph" ? 5 : 0, llm_ms: 20, other_ms: 1 } };
  }));
  return { run_id: "t", created_at: "2026-01-01", config: { engines, n_questions: qs.length, qids: qs.map(([q]) => q), concurrency: over.concurrency ?? 1, warmup: over.warmup ?? 1, rerank_mode: "none", llm_mode: over.mode ?? "llm", judge: "j", hyperparams: {} },
    graph_build_er: null, results: [...results, ...((over.extra ?? []) as BenchRow[])] };
}
const row = (ev: ReturnType<typeof buildEvaluation>, id: string) => ev.matrix.find((m) => m.id === id)!;
const mean = (ev: ReturnType<typeof buildEvaluation>, id: string, e: EngineId) => row(ev, id).cells[e]!.stat!.mean;

describe("per-type matrix rows (computed from the rows, not typed in)", () => {
  const ev = buildEvaluation(mkRun(), REF);
  it("averages recall per question type and engine", () => {
    expect(mean(ev, "simple_keyword", "standard")).toBeCloseTo(1, 10);
    expect(mean(ev, "multi_hop", "standard")).toBeCloseTo(0.5, 10);
    expect(mean(ev, "multi_hop", "graph")).toBeCloseTo(0.95, 10);
    expect(mean(ev, "vocab_mismatch", "hyde")).toBeCloseTo(0.7, 10);
    expect(row(ev, "vocab_mismatch").cells.standard!.stat!.n).toBe(2);
  });
  it("picks winners, reports ties, and does not call a 2-question lead 'clear'", () => {
    expect(row(ev, "simple_keyword").winner!.best.sort()).toEqual(["hyde", "standard"]); // tied at 100%
    const multi = row(ev, "multi_hop").winner!;
    expect(multi.best).toEqual(["graph"]);
    expect(multi.margin).toBeCloseTo(0.45, 10);
    expect(multi.clear).toBe(false); // n=2: the intervals are enormous
    expect(row(ev, "vocab_mismatch").winner!.best).toEqual(["hyde"]);
  });
});

describe("pickWinner", () => {
  const s = (values: number[]): MetricStat => stat(values);
  it("needs two engines with data, and handles direction", () => {
    expect(pickWinner({ graph: s([0.5]) }, "higher")).toBeNull();
    expect(pickWinner({ graph: s([]), hyde: s([1]) }, "higher")).toBeNull();
    expect(pickWinner({ a: s([100, 110]), b: s([300, 310]) } as never, "lower")!.best).toEqual(["a"]);
  });
  it("shows no interval below 3 questions, so a 2-question lead can never be 'clear'", () => {
    expect(stat([0, 1]).ci).toBeNull();
    expect(stat([0, 1, 0.5]).ci).not.toBeNull();
    expect(pickWinner({ graph: stat([1, 1]), hyde: stat([0, 0]) }, "higher")!.clear).toBe(false); // identical-looking certainty on 2 points is not evidence
    expect(pickWinner({ graph: stat([1, 1, 1]), hyde: stat([0, 0, 0]) }, "higher")!.clear).toBe(true);
  });
  it("a ratio's interval never leaves 0-100%", () => {
    const [lo, hi] = stat([0.2, 0.9, 1, 1, 0.95], [0, 1]).ci!;
    expect(lo).toBeGreaterThanOrEqual(0);
    expect(hi).toBeLessThanOrEqual(1);
    expect(stat([0.2, 0.9, 1, 1, 0.95]).ci![1]).toBeGreaterThan(1); // unbounded (latency-style) it would
  });
  it("is 'clear' only when the 95% intervals do not overlap", () => {
    const hi = s(Array.from({ length: 20 }, (_, i) => 0.9 + (i % 2) * 0.02)), lo = s(Array.from({ length: 20 }, (_, i) => 0.3 + (i % 2) * 0.02));
    expect(pickWinner({ graph: hi, hyde: lo }, "higher")!.clear).toBe(true);
    const near = s(Array.from({ length: 20 }, (_, i) => 0.86 + (i % 5) * 0.02)); // mean 0.90 vs 0.91: intervals overlap
    expect(pickWinner({ graph: hi, hyde: near }, "higher")!.clear).toBe(false);
    const w = pickWinner({ graph: lo, hyde: hi }, "lower")!;
    expect(w.best).toEqual(["graph"]);
    expect(w.clear).toBe(true);
  });
});

describe("latency, hallucination risk and offline runs", () => {
  const ev = buildEvaluation(mkRun(), REF);
  it("latency statistics come from the measured per-question totals", () => {
    const l = ev.perEngine.standard.latency;
    expect([l.total.mean, l.p50, l.box!.median]).toEqual([350, 350, 350]);
    expect(l.p95).toBeCloseTo(575, 10);
    expect(l.buckets).toEqual({ retrieval: 10, graph: 0, llm: 20, other: 1 });
    expect(row(ev, "latency").winner!.best).toEqual(["standard"]);
  });
  it("risk = 1 - measured faithfulness, with bands", () => {
    expect(ev.perEngine.standard.risk).toEqual({ value: 0, band: "low" });
    expect(ev.perEngine.hyde.risk!.band).toBe("low"); // 10% is the edge of 'low'
    expect(ev.perEngine.graph.risk!.value).toBeCloseTo(0.3, 10);
    expect(ev.perEngine.graph.risk!.band).toBe("high");
    expect(row(ev, "risk").winner!.best).toEqual(["standard"]);
    expect(row(ev, "risk").cells.graph!.band).toBe("high");
  });
  it("an offline run has NO hallucination risk and no faithfulness numbers in the matrix", () => {
    const off = buildEvaluation(mkRun({ mode: "offline" }), REF);
    expect(off.perEngine.standard.risk).toBeNull();
    expect(row(off, "risk").winner).toBeNull();
    expect(row(off, "risk").unavailable).toMatch(/offline proxy judge/);
    expect(row(off, "multi_hop").cells.graph!.secondary).toBeUndefined();
    expect(off.verdict.caveats.join(" ")).toMatch(/Offline run/);
    expect(off.verdict.bullets.join(" ")).not.toMatch(/Hallucination risk/);
  });
});

describe("reference expectations are compared, never mixed into the results", () => {
  it("computes measured/reference ratios and checks the speed ordering", () => {
    const ev = buildEvaluation(mkRun(), REF);
    const r = Object.fromEntries(ev.reference!.rows.map((x) => [x.engine, x]));
    expect(r.standard).toMatchObject({ referenceMs: 450, measuredMs: 350, verdict: "faster" });
    expect(r.standard!.ratio).toBeCloseTo(350 / 450, 10);
    expect(r.hyde!.verdict).toBe("close");
    expect(r.graph!.verdict).toBe("close");
    expect(ev.reference!.referenceOrder).toEqual(["standard", "graph", "hyde"]);
    expect(ev.reference!.sameOrder).toBe(true);
    expect(ev.reference!.source).toBe("PDF");
  });
  it("says so plainly when the measured ordering differs from the expectation", () => {
    const slowGraph = { ...DATA, graph: { ...DATA.graph, ms: [3000, 3000, 3000, 3000, 3000, 3000] } };
    const ev = buildEvaluation(mkRun({ data: slowGraph }), REF);
    expect(ev.reference!.sameOrder).toBe(false);
    expect(ev.reference!.rows.find((x) => x.engine === "graph")!.verdict).toBe("slower");
    const b = ev.verdict.bullets.join("\n");
    expect(b).toMatch(/differs from the expected one/);
    expect(b).toMatch(/Graph RAG measured slower than expected/);
    expect(b).toMatch(/expectation, not a measurement/);
  });
  it("an offline run is NOT compared with the reference (its latency has no LLM in it)", () => {
    const ev = buildEvaluation(mkRun({ mode: "offline" }), REF);
    expect(ev.reference!.comparable).toBe(false);
    expect(ev.reference!.rows.every((r) => r.verdict === null && r.measuredMs !== null && r.referenceMs !== null)).toBe(true);
    expect(ev.reference!.sameOrder).toBeNull();
    expect(ev.verdict.bullets.join(" ")).toMatch(/not comparable.*no real LLM time/);
    expect(ev.verdict.bullets.join(" ")).not.toMatch(/measured slower than expected|differs from the expected/);
  });
  it("without a reference file there is no reference comparison at all", () => {
    const ev = buildEvaluation(mkRun(), null);
    expect(ev.reference).toBeNull();
    expect(ev.verdict.bullets.join(" ")).not.toMatch(/reference/i);
  });
  it("the reference values never appear in any measured statistic", () => {
    const ev = buildEvaluation(mkRun(), REF);
    for (const e of ev.engines) expect([450, 1200, 850]).not.toContain(ev.perEngine[e].latency.total.mean);
  });
});

describe("use cases and the verdict follow the measured wins", () => {
  const ev = buildEvaluation(mkRun(), REF);
  it("derives each engine's use case from the rows it won", () => {
    expect(ev.useCases.standard!.wins.sort()).toEqual(["latency", "risk", "simple_keyword"]);
    expect(ev.useCases.standard!.text).toMatch(/keyword.*latency-sensitive.*compliance-critical|latency-sensitive/);
    expect(ev.useCases.graph!.wins).toEqual(["multi_hop"]);
    expect(ev.useCases.graph!.text).toMatch(/relational, cross-document/);
    expect(ev.useCases.hyde!.wins.sort()).toEqual(["simple_keyword", "vocab_mismatch"]);
  });
  it("an engine that won nothing says so instead of being given a flattering use case", () => {
    const nothing = buildEvaluation(mkRun({ data: { ...DATA, hyde: { recall: [0.1, 0.1, 0.1, 0.1, 0.1, 0.1], faith: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], ms: [9000, 9000, 9000, 9000, 9000, 9000] } } }), REF);
    expect(nothing.useCases.hyde!.text).toMatch(/No row won/);
  });
  it("headline counts wins honestly (a partial tie counts for every tied engine)", () => {
    expect(ev.verdict.headline).toMatch(/Standard RAG led on 3 of the 5 rows where the engines differed/);
    expect(ev.verdict.headline).toMatch(/clear beyond statistical uncertainty on 2 of 5/); // latency and risk; the 2-question recall leads are not
  });
  it("a row where EVERY engine ties is 'no difference', not a win for all of them", () => {
    const flat = { standard: { ...DATA.standard, recall: [1, 1, 0.5, 0.5, 0.5, 0.5] }, hyde: { ...DATA.hyde, recall: [1, 1, 0.5, 0.5, 0.5, 0.5] }, graph: { ...DATA.graph, recall: [1, 1, 0.5, 0.5, 0.5, 0.5] } };
    const e2 = buildEvaluation(mkRun({ data: flat }), REF);
    expect(row(e2, "simple_keyword").winner!.best).toHaveLength(3); // the matrix still shows the tie
    expect(e2.useCases.graph!.wins).not.toContain("simple_keyword"); // ...but nobody is credited with a use case for it
    expect(e2.useCases.standard!.wins).not.toContain("multi_hop");
    expect(e2.verdict.headline).toMatch(/The engines did not differ on 3 rows/);
    expect(e2.verdict.headline).toMatch(/of the 2 rows where the engines differed/); // latency and risk only
    expect(e2.verdict.bullets.join(" ")).toMatch(/Standard RAG, HyDE RAG and Graph RAG tied at 100\.0% recall \(no difference between the engines\)/);
  });
  it("when no row separates the engines the headline says so", () => {
    const same = { standard: DATA.standard, hyde: DATA.standard, graph: DATA.standard };
    const e3 = buildEvaluation(mkRun({ data: same }), REF);
    expect(e3.verdict.headline).toBe("The engines did not differ on any of the 5 compared rows.");
    expect(Object.values(e3.useCases).every((u) => /No row won/.test(u!.text))).toBe(true);
  });
  it("joins engine names as a readable list", () => {
    const slow = { ...DATA, standard: { ...DATA.standard, ms: [5000, 5000, 5000, 5000, 5000, 5000] }, hyde: { ...DATA.hyde, ms: [9000, 9000, 9000, 9000, 9000, 9000] }, graph: { ...DATA.graph, ms: [7000, 7000, 7000, 7000, 7000, 7000] } };
    expect(buildEvaluation(mkRun({ data: slow }), REF).verdict.bullets.join(" ")).toMatch(/Standard RAG, HyDE RAG and Graph RAG measured slower than expected/);
  });
  it("says 'too few questions' (not 'intervals overlap') when no interval exists", () => {
    expect(ev.verdict.bullets.join(" ")).toMatch(/Multi-hop relational queries: .*Too few questions to establish this lead/);
  });
  it("reports when Graph RAG does not lead on multi-hop questions", () => {
    expect(ev.verdict.bullets.join(" ")).toMatch(/Graph RAG leads on multi-hop/);
    const worse = buildEvaluation(mkRun({ data: { ...DATA, graph: { ...DATA.graph, recall: [1, 0.8, 0.1, 0.1, 0.5, 0.7] } } }), REF);
    expect(worse.verdict.bullets.join(" ")).toMatch(/Graph RAG did NOT lead on multi-hop/);
  });
  it("caveats cover sample size, warm-up and contention", () => {
    const c = buildEvaluation(mkRun({ warmup: 0, concurrency: 3 }), REF).verdict.caveats.join(" ");
    expect(c).toMatch(/6 questions per engine: a small sample/);
    expect(c).toMatch(/Fewer than 5 questions for: Simple keyword queries/);
    expect(c).toMatch(/3 at a time/);
    expect(c).toMatch(/No warm-up/);
    expect(c).toMatch(/Entity-relation accuracy exists only for the Graph engine/);
  });
});

describe("missing data", () => {
  it("excludes failed runs from averages and counts them", () => {
    const run = mkRun({ extra: [{ qid: "S1", type: "simple_keyword", area: "tax", engine: "standard", question: "x", error: "boom" }] });
    const ev = buildEvaluation(run, REF);
    expect(ev.perEngine.standard.failed).toBe(1);
    expect(ev.perEngine.standard.rows).toBe(6);
    expect(ev.verdict.caveats.join(" ")).toMatch(/1 question run failed and is excluded/);
  });
  it("a subset run: types without questions say so and take no part in the ranking", () => {
    const only = QS.filter(([, t]) => t === "multi_hop");
    const ev = buildEvaluation(mkRun({ questions: only }), REF);
    expect(row(ev, "simple_keyword").unavailable).toMatch(/No question of this type/);
    expect(ev.verdict.headline).toMatch(/of the 3 rows where the engines differed/); // multi_hop + latency + risk
    expect(ev.verdict.bullets.join(" ")).not.toMatch(/Simple keyword queries:/);
  });
  it("works for two engines only (no Graph column, no use case for it)", () => {
    const ev = buildEvaluation(mkRun({ engines: ["standard", "hyde"] }), REF);
    expect(ev.engines).toEqual(["standard", "hyde"]);
    expect(ev.useCases.graph).toBeUndefined();
    expect(ev.verdict.bullets.join(" ")).not.toMatch(/Graph RAG did NOT/);
  });
  it("engine ER metrics: only the graph engine has values", () => {
    const ev = buildEvaluation(mkRun(), REF);
    expect(ev.perEngine.graph.erLinkF1.mean).toBe(0.5);
    expect(ev.perEngine.standard.erLinkF1.n).toBe(0);
    expect(ev.perEngine.standard.erLinkF1.mean).toBeNull();
  });
});
