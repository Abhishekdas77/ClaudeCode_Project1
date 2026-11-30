import { describe, expect, it } from "vitest";
import type { EngineKpis, KpisResponse } from "../api/responses";
import { buildTiles, latencyBars } from "./kpiModel";
import { sparkline } from "./sparkline";

const stat = (mean: number, n = 5) => ({ n, mean, p50: mean, p95: mean * 2, min: mean / 2, max: mean * 2 });
const engine = (over: Partial<EngineKpis> = {}): EngineKpis => ({
  chat_runs: 0, latency: null, citation_validity: null, gap_rate: null, mean_iterations: null, series: { latency: [], benchmark: null }, benchmark: null, ...over });
const kpis = (engines: KpisResponse["engines"], run: KpisResponse["benchmark_run"] = null): KpisResponse => ({ engines, history_runs: 0, benchmark_run: run });
const RUN = (mode: "llm" | "offline" = "llm"): NonNullable<KpisResponse["benchmark_run"]> => ({
  run_id: "r1", created_at: "t", llm_mode: mode, n_questions: 36,
  graph_build_er: { entity_resolution_accuracy: 0.9, links_correct: 9, links_total: 10, triple_recall: 0.75, correct_triples: 3, gold_triples: 4, triple_precision: 0.5, triple_f1: 0.6 } });
const BENCH = { recall: { mean: 0.8, n: 36 }, faithfulness: { mean: 0.9, n: 30 }, er_link_f1: { mean: 0.5, n: 12 }, er_triple_coverage: null, n_questions: 36 };
const tile = (t: ReturnType<typeof buildTiles>, id: string) => t.find((x) => x.id === id)!;

describe("buildTiles", () => {
  it("shows 'no data' instead of numbers when nothing was measured", () => {
    for (const k of [null, kpis({})]) {
      const t = buildTiles(k, "graph");
      expect(t.map((x) => x.id)).toEqual(["recall", "faithfulness", "er", "latency"]);
      expect(t.every((x) => x.state === "nodata" && x.value === undefined)).toBe(true);
      expect(tile(t, "recall").reason).toMatch(/Benchmark tab/);
      expect(tile(t, "latency").reason).toMatch(/chat tab/);
    }
  });

  it("takes quality values from the latest benchmark and says where they come from", () => {
    const t = buildTiles(kpis({ graph: engine({ benchmark: BENCH, series: { latency: [], benchmark: { recall: [{ qid: "a", value: 1 }, { qid: "b", value: null }], faithfulness: [], er_link_f1: [] } } }) }, RUN()), "graph");
    expect(tile(t, "recall")).toMatchObject({ state: "value", value: "80.0%", sub: "mean of 36 questions", source: "benchmark r1 · 36 questions" });
    expect(tile(t, "recall").series).toEqual([1, null]);
    expect(tile(t, "faithfulness")).toMatchObject({ value: "90.0%", sub: "mean of 30 questions" });
    expect(tile(t, "faithfulness").badge).toBeUndefined();
  });

  it("flags faithfulness from an offline benchmark as a proxy, and labels the run", () => {
    const t = buildTiles(kpis({ graph: engine({ benchmark: BENCH }) }, RUN("offline")), "graph");
    expect(tile(t, "faithfulness").badge?.text).toBe("offline proxy judge");
    expect(tile(t, "recall").badge).toBeUndefined();
    expect(tile(t, "recall").source).toContain("offline run");
  });

  it("entity-relation accuracy: headline = gold relations resolved, graph engine only, no value without gold triples", () => {
    const g = buildTiles(kpis({ graph: engine({ benchmark: BENCH }) }, RUN()), "graph");
    expect(tile(g, "er")).toMatchObject({ state: "value", value: "75.0%" });
    expect(tile(g, "er").sub).toBe("3/4 gold relations resolved · entities 90.0% (9/10)");
    const s = buildTiles(kpis({ standard: engine({ benchmark: BENCH }) }, RUN()), "standard");
    expect(tile(s, "er")).toMatchObject({ state: "na", series: [] });
    expect(tile(s, "er").value).toBeUndefined();
    const run = RUN();
    run.graph_build_er.triple_recall = null;
    expect(tile(buildTiles(kpis({ graph: engine({ benchmark: BENCH }) }, run), "graph"), "er").state).toBe("nodata");
  });

  it("latency: mean/p50/p95 over live chat runs and a series of the real per-query totals", () => {
    const t = buildTiles(kpis({ hyde: engine({ latency: { n: 3, total: stat(1200, 3), buckets: {}, share: {} }, series: { latency: [{ ts: "a", total_ms: 1000, retrieval_ms: 1, graph_traversal_ms: 0, llm_ms: 1, other_ms: 0 }, { ts: "b", total_ms: 1400, retrieval_ms: 1, graph_traversal_ms: 0, llm_ms: 1, other_ms: 0 }], benchmark: null } }) }), "hyde");
    expect(tile(t, "latency")).toMatchObject({ state: "value", value: "1.20 s", sub: "mean of 3 chat queries · p50 1.20 s · p95 2.40 s", series: [1000, 1400] });
    expect(buildTiles(kpis({ hyde: engine({ latency: { n: 1, total: stat(50, 1), buckets: {}, share: {} } }) }), "hyde")[3]!.sub).toContain("1 chat query");
  });

  it("switching engine switches every tile (an engine without data shows none)", () => {
    const k = kpis({ graph: engine({ benchmark: BENCH, latency: { n: 2, total: stat(900, 2), buckets: {}, share: {} } }) }, RUN());
    expect(tile(buildTiles(k, "graph"), "latency").state).toBe("value");
    expect(buildTiles(k, "standard").every((x) => x.state !== "value")).toBe(true);
  });
});

describe("latencyBars", () => {
  it("lists only engines with measured runs, with the four buckets in a fixed order", () => {
    const b = latencyBars(kpis({
      graph: engine({ latency: { n: 4, total: stat(1000, 4), buckets: { retrieval_ms: stat(300), graph_traversal_ms: stat(100), llm_ms: stat(550), other_ms: stat(50) }, share: {} } }),
      standard: engine({ chat_runs: 0 }) }));
    expect(b).toHaveLength(1);
    expect(b[0]).toMatchObject({ engine: "graph", n: 4, total: 1000 });
    expect(b[0]!.segments.map((s) => [s.key, s.ms])).toEqual([["retrieval_ms", 300], ["graph_traversal_ms", 100], ["llm_ms", 550], ["other_ms", 50]]);
    expect(latencyBars(null)).toEqual([]);
  });
  it("a bucket that was never measured counts as 0 ms of the bar, not as a guess", () => {
    const b = latencyBars(kpis({ standard: engine({ latency: { n: 1, total: stat(400, 1), buckets: { retrieval_ms: stat(100), llm_ms: stat(300) }, share: {} } }) }));
    expect(b[0]!.segments.find((s) => s.key === "graph_traversal_ms")!.ms).toBe(0);
  });
});

describe("sparkline", () => {
  it("scales to the data range and puts the last point at the right edge", () => {
    const s = sparkline([10, 20, 15], 100, 30, 0);
    expect(s.paths).toEqual(["M0.0 30.0 L50.0 0.0 L100.0 15.0"]);
    expect(s.last).toEqual({ x: 100, y: 15 });
    expect([s.min, s.max, s.n]).toEqual([10, 20, 3]);
  });
  it("leaves a gap for a missing value instead of interpolating it", () => {
    const s = sparkline([1, 2, null, 3, 4], 100, 20, 0);
    expect(s.paths).toHaveLength(2);
    expect(s.paths[0]).toBe("M0.0 20.0 L25.0 13.3"); // range 1..4: the 2 is a third of the way up
    expect(s.paths[1]).toBe("M75.0 6.7 L100.0 0.0"); // the line restarts after the gap at the 4th position (x = 75)
    expect(s.n).toBe(4);
  });
  it("handles empty, all-null, single and flat series", () => {
    expect(sparkline([], 100, 20).last).toBeNull();
    expect(sparkline([null, null], 100, 20)).toMatchObject({ paths: [], last: null, n: 0 });
    const one = sparkline([5], 100, 20);
    expect(one.paths).toEqual([]);
    expect(one.dots).toEqual([{ x: 50, y: 10 }]);
    expect(one.last).toEqual({ x: 50, y: 10 });
    const flat = sparkline([7, 7, 7], 100, 20, 0);
    expect(flat.paths[0]).toBe("M0.0 10.0 L50.0 10.0 L100.0 10.0");
    const iso = sparkline([1, null, 2], 100, 20, 0);
    expect(iso.paths).toEqual([]);
    expect(iso.dots).toHaveLength(2);
  });
});

import { checkChunking, checkInteger, clamp } from "./validate";

describe("field validation", () => {
  it("accepts whole numbers inside the range and explains everything else", () => {
    expect(checkInteger("3", 1, 10)).toEqual({ value: 3, error: null });
    expect(checkInteger(" 10 ", 1, 10).value).toBe(10);
    expect(checkInteger("0", 1, 10)).toEqual({ value: null, error: "Must be from 1 to 10" });
    expect(checkInteger("11", 1, 10).error).toBe("Must be from 1 to 10");
    for (const bad of ["", "abc", "2.5", "1e3", "--1", "3 4"]) expect(checkInteger(bad, 1, 10)).toEqual({ value: null, error: "Enter a whole number from 1 to 10" });
    expect(checkInteger("5", 0, null).value).toBe(5);
    expect(checkInteger("-1", 0, null).error).toBe("Must be of 0 or more");
  });
  it("keeps the overlap strictly below the chunk size", () => {
    const size = { min: 50, max: 4096 };
    expect(checkChunking("600", "60", size, 0)).toEqual({ size: { value: 600, error: null }, overlap: { value: 60, error: null } });
    expect(checkChunking("600", "599", size, 0).overlap.value).toBe(599);
    expect(checkChunking("600", "600", size, 0).overlap).toEqual({ value: null, error: "Must be smaller than the chunk size (600)" });
    expect(checkChunking("100", "250", size, 0).overlap.error).toBe("Must be smaller than the chunk size (100)");
    expect(checkChunking("10", "5", size, 0).size.error).toBe("Must be from 50 to 4096");
    expect(checkChunking("abc", "5", size, 0).overlap.value).toBe(5); // size unknown: the overlap is only range-checked
    expect(checkChunking("600", "-3", size, 0).overlap.error).toMatch(/Must be/);
  });
  it("clamps for the slider", () => {
    expect([clamp(5, 1, 3), clamp(-1, 1, 3), clamp(2, 1, 3)]).toEqual([3, 1, 2]);
  });
});
