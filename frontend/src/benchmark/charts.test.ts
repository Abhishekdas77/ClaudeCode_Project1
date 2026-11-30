import { describe, expect, it } from "vitest";
import { barPanels, logPos, logTicks, polar, polygonPoints, radarModel, suggestLogScale } from "./charts";
import { buildEvaluation } from "./evaluation";
import type { BenchRow, BenchRun, EngineId, QuestionType } from "./types";

const mk = (mode: "llm" | "offline" = "llm", types: QuestionType[] = ["simple_keyword", "multi_hop", "vocab_mismatch"]): BenchRun => {
  const rec: Record<EngineId, number> = { standard: 0.5, hyde: 0.6, graph: 0.9 }, ms: Record<EngineId, number> = { standard: 100, hyde: 400, graph: 200 };
  const results: BenchRow[] = (["standard", "hyde", "graph"] as EngineId[]).flatMap((engine) => types.map((type, i) => ({ qid: `Q${i}`, type, area: "tax", engine, question: "q", recall: rec[engine], faithfulness: 0.8, citation_validity: 1,
    er_link_f1: engine === "graph" ? 0.7 : null, timings: { total_ms: ms[engine] } })));
  return { run_id: "c", created_at: "t", config: { engines: ["standard", "hyde", "graph"], n_questions: types.length, qids: [], concurrency: 1, warmup: 1, rerank_mode: "none", llm_mode: mode, judge: "j", hyperparams: {} }, graph_build_er: null, results };
};

describe("grouped bar panels", () => {
  const p = Object.fromEntries(barPanels(buildEvaluation(mk(), null)).map((x) => [x.id, x]));
  it("one panel per KPI with its own unit (no shared axis between percent and ms)", () => {
    expect(Object.keys(p)).toEqual(["recall", "faithfulness", "er", "latency"]);
    expect([p.recall!.kind, p.latency!.kind]).toEqual(["ratio", "ms"]);
  });
  it("winners follow the metric's direction", () => {
    expect(p.recall!.winners).toEqual(["graph"]);
    expect(p.latency!.winners).toEqual(["standard"]); // lower is better
    expect(p.faithfulness!.winners.sort()).toEqual(["graph", "hyde", "standard"]); // 0.8 everywhere: a three-way tie
  });
  it("entity-relation accuracy exists for the graph engine only, and is not ranked", () => {
    expect(p.er!.bars.map((b) => [b.engine, b.stat === null, b.note])).toEqual([["standard", true, "graph only"], ["hyde", true, "graph only"], ["graph", false, undefined]]);
    expect(p.er!.bars[2]!.stat!.mean).toBeCloseTo(0.7, 10);
    expect(p.er!.winners).toEqual([]);
  });
  it("faithfulness of an offline run is withheld, not drawn", () => {
    const off = Object.fromEntries(barPanels(buildEvaluation(mk("offline"), null)).map((x) => [x.id, x]));
    expect(off.faithfulness!.unavailable).toMatch(/offline proxy/);
    expect(off.faithfulness!.bars.every((b) => b.stat === null)).toBe(true);
    expect(off.faithfulness!.winners).toEqual([]);
  });
});

describe("radar model", () => {
  it("normalises speed against the fastest engine and keeps all measured axes", () => {
    const r = radarModel(buildEvaluation(mk(), null));
    expect(r.axes.map((a) => a.id)).toEqual(["simple_keyword", "multi_hop", "vocab_mismatch", "faithfulness", "speed"]);
    expect(r.axes.map((a) => a.label)).toEqual(["Keyword recall", "Multi-hop recall", "Vocabulary recall", "Faithfulness", "Speed"]); // short enough to fit beside the chart
    const speed = (e: EngineId) => r.series.find((s) => s.engine === e)!.values.at(-1)!;
    expect([speed("standard"), speed("graph"), speed("hyde")]).toEqual([1, 0.5, 0.25]);
    expect(r.series.find((s) => s.engine === "graph")!.values.slice(0, 3)).toEqual([0.9, 0.9, 0.9]);
  });
  it("drops an axis nobody can be compared on, and says why", () => {
    const only = radarModel(buildEvaluation(mk("llm", ["multi_hop"]), null));
    expect(only.axes.map((a) => a.id)).toEqual(["multi_hop", "faithfulness", "speed"]);
    expect(only.notes.join(" ")).toMatch(/Keyword recall left out/);
    const off = radarModel(buildEvaluation(mk("offline"), null));
    expect(off.axes.map((a) => a.id)).not.toContain("faithfulness");
    expect(off.notes.join(" ")).toMatch(/offline proxy judge/);
  });
});

describe("polar geometry", () => {
  it("axis 0 points up and axes run clockwise", () => {
    const top = polar(100, 100, 50, 0, 4), right = polar(100, 100, 50, 1, 4), bottom = polar(100, 100, 50, 2, 4);
    expect([Math.round(top.x), Math.round(top.y)]).toEqual([100, 50]);
    expect([Math.round(right.x), Math.round(right.y)]).toEqual([150, 100]);
    expect([Math.round(bottom.x), Math.round(bottom.y)]).toEqual([100, 150]);
  });
  it("polygon points scale with the value and clamp to the outer ring", () => {
    expect(polygonPoints([1, 1, 1, 1], 100, 100, 50)).toBe("100.0,50.0 150.0,100.0 100.0,150.0 50.0,100.0");
    expect(polygonPoints([2, 0, -1, 0.5], 100, 100, 50).split(" ")[0]).toBe("100.0,50.0");
    expect(polygonPoints([0, 0, 0], 10, 10, 50)).toBe("10.0,10.0 10.0,10.0 10.0,10.0");
  });
});


describe("latency axis", () => {
  it("suggests a log axis only when the engines differ by more than ~30x", () => {
    expect(suggestLogScale([15, 32, 13000])).toBe(true);
    expect(suggestLogScale([300, 450, 900])).toBe(false);
    expect(suggestLogScale([100])).toBe(false);
    expect(suggestLogScale([0, 5000])).toBe(false); // a zero is no measurement of a ratio
  });
  it("decade ticks cover the data and positions are monotonic on 0..1", () => {
    expect(logTicks(13161)).toEqual([1, 10, 100, 1000, 10000, 100000]);
    expect(logTicks(0.2)).toEqual([1, 10]);
    const top = 100000;
    expect([logPos(1, top), logPos(1000, top), logPos(100000, top)]).toEqual([0, 0.6, 1]);
    expect(logPos(0.01, top)).toBe(0);
    expect(logPos(1e9, top)).toBe(1);
  });
});
