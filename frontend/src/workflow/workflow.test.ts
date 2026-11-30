import { describe, expect, it } from "vitest";
import type { CompareContextChunk, CompareRow, EngineTopology, NodeRunEvent } from "../api/responses";
import { configDiff, diffChunks, kpiRows, latencyRows, wordDiff, wordSimilarity } from "./diff";
import { layoutDag, NODE_H, NODE_W } from "./layout";
import { applyRunEvent, emptyTrace, nodeVisual, totalMs, type RunTrace } from "./runState";

const edge = (s: string, t: string, conditional = false) => ({ id: `${s}->${t}`, source: s, target: t, conditional, toggleable: true, enabled: true });
const node = (id: string) => ({ id, label: id, kind: "retrieval" as const, enabled: true });
const GRAPH: EngineTopology = {
  engine: "graph", entry: "expand", cycle: true,
  nodes: ["expand", "vector", "bm25", "graph", "fuse", "rerank", "evidence_check", "expand_hop", "synthesize"].map(node),
  edges: [edge("expand", "vector"), edge("expand", "bm25"), edge("expand", "graph"), edge("vector", "fuse"), edge("bm25", "fuse"), edge("graph", "fuse"),
    edge("fuse", "rerank"), edge("rerank", "evidence_check"), edge("evidence_check", "expand_hop", true), edge("evidence_check", "synthesize", true), edge("expand_hop", "graph")],
};
const CHAIN: EngineTopology = { engine: "hyde", entry: "hyde_expand", cycle: false, nodes: ["hyde_expand", "vector", "synthesize"].map(node), edges: [edge("hyde_expand", "vector"), edge("vector", "synthesize")] };

describe("layoutDag", () => {
  const L = layoutDag(GRAPH);
  it("places every node, left to right in pipeline order", () => {
    expect(L.positions.size).toBe(GRAPH.nodes.length);
    const x = (id: string) => L.positions.get(id)!.x;
    expect(x("expand")).toBeLessThan(x("vector"));
    expect(x("vector")).toBe(x("bm25")); expect(x("bm25")).toBe(x("graph"));
    expect(x("graph")).toBeLessThan(x("fuse")); expect(x("fuse")).toBeLessThan(x("rerank"));
    expect(x("rerank")).toBeLessThan(x("evidence_check")); expect(x("evidence_check")).toBeLessThan(x("synthesize"));
  });
  it("finds the hop cycle as the only back edge and hangs the hop node below the evidence check", () => {
    expect([...L.backEdges]).toEqual(["expand_hop->graph"]);
    const hop = L.positions.get("expand_hop")!, chk = L.positions.get("evidence_check")!;
    expect(hop.x).toBe(chk.x);
    expect(hop.y).toBeGreaterThan(chk.y + NODE_H);
    expect(L.handles.get("evidence_check->expand_hop")).toEqual({ source: "b-out", target: "t-in" });
    expect(L.handles.get("expand_hop->graph")).toEqual({ source: "l-out", target: "b-in" });
    expect(L.handles.get("fuse->rerank")).toEqual({ source: "r-out", target: "l-in" });
  });
  it("never overlaps two nodes", () => {
    const p = [...L.positions.values()];
    for (let i = 0; i < p.length; i++)
      for (let j = i + 1; j < p.length; j++) expect(Math.abs(p[i]!.x - p[j]!.x) >= NODE_W || Math.abs(p[i]!.y - p[j]!.y) >= NODE_H).toBe(true);
  });
  it("lays out a plain chain without back edges", () => {
    const c = layoutDag(CHAIN);
    expect(c.backEdges.size).toBe(0);
    expect([...c.positions.values()].map((v) => v.x)).toEqual([0, 262, 524]);
  });
});

const ev = (node: string, status: NodeRunEvent["status"], extra: Partial<NodeRunEvent> = {}): NodeRunEvent => ({ node, engine: "graph", status, ...extra });
const play = (events: NodeRunEvent[]): RunTrace => events.reduce((t, e) => applyRunEvent(t, e, GRAPH.edges), emptyTrace());

describe("run trace", () => {
  it("opens an execution on start and completes it with duration, input and output", () => {
    const t = play([ev("expand", "started", { input: { query: "q" } }), ev("expand", "ok", { duration_ms: 12.5, input: { query: "q" }, output: { expanded_queries: { n: 2 } } })]);
    expect(t.nodeRuns.expand).toEqual([{ status: "ok", duration_ms: 12.5, input: { query: "q" }, output: { expanded_queries: { n: 2 } }, error: undefined, ts: undefined }]);
    expect(nodeVisual(t.nodeRuns.expand)).toBe("done");
    expect(nodeVisual(play([ev("expand", "started")]).nodeRuns.expand)).toBe("running");
    expect(nodeVisual(undefined)).toBe("idle");
    expect(nodeVisual(play([ev("rerank", "started"), ev("rerank", "skipped")]).nodeRuns.rerank)).toBe("skipped");
  });
  it("marks an edge as taken when its target starts after its source finished", () => {
    let t = play([ev("expand", "started"), ev("expand", "ok")]);
    expect(t.edgeTaken).toEqual({});
    t = applyRunEvent(t, ev("vector", "started"), GRAPH.edges);
    expect(t.edgeTaken).toEqual({ "expand->vector": 1 });
    t = applyRunEvent(t, ev("graph", "started"), GRAPH.edges);
    expect(t.edgeTaken["expand->graph"]).toBe(1);
  });
  it("counts the cyclic edges once per extra hop (a node that runs again)", () => {
    const seq = (n: string, ms = 5) => [ev(n, "started"), ev(n, "ok", { duration_ms: ms })];
    const t = play([...seq("expand"), ...seq("graph"), ...seq("fuse"), ...seq("rerank"), ...seq("evidence_check"), ...seq("expand_hop"), ...seq("graph", 7), ...seq("evidence_check"), ...seq("synthesize")]);
    expect(t.nodeRuns.graph).toHaveLength(2);
    expect(t.edgeTaken["evidence_check->expand_hop"]).toBe(1);
    expect(t.edgeTaken["expand_hop->graph"]).toBe(1);
    expect(t.edgeTaken["expand->graph"]).toBe(1); // not taken again by the second graph run
    expect(t.edgeTaken["evidence_check->synthesize"]).toBe(1);
    expect(totalMs(t.nodeRuns.graph)).toBe(12);
  });
  it("tolerates a closing event without its start and does not mutate the previous trace", () => {
    const before = play([ev("expand", "started")]);
    const snap = JSON.stringify(before);
    const after = applyRunEvent(before, ev("expand", "ok", { duration_ms: 3 }), GRAPH.edges);
    expect(JSON.stringify(before)).toBe(snap);
    expect(after.nodeRuns.expand).toHaveLength(1);
    expect(play([ev("fuse", "ok", { duration_ms: 1 })]).nodeRuns.fuse).toHaveLength(1);
  });
  it("records errors on the failing execution", () => {
    const t = play([ev("vector", "started"), ev("vector", "error", { error: "vector: boom", duration_ms: 2 })]);
    expect(nodeVisual(t.nodeRuns.vector)).toBe("error");
    expect(t.nodeRuns.vector![0]!.error).toBe("vector: boom");
  });
});

describe("wordDiff", () => {
  const text = (s: ReturnType<typeof wordDiff>, op: string) => s.filter((x) => x.op === op).map((x) => x.text.trim());
  it("is empty-safe and identity-safe", () => {
    expect(wordDiff("", "")).toEqual([]);
    expect(wordDiff("same words here", "same words here")).toEqual([{ op: "eq", text: "same words here" }]);
    expect(wordSimilarity("a b c", "a b c")).toBe(1);
    expect(wordSimilarity("", "")).toBe(1);
  });
  it("finds inserted, deleted and replaced words in order", () => {
    const d = wordDiff("the rate is 2% under section 194", "the rate is 1% under section 194C now");
    expect(text(d, "del")).toEqual(["2%", "194"]);
    expect(text(d, "ins")).toEqual(["1%", "194C now"]);
    expect(d.filter((s) => s.op === "eq").map((s) => s.text).join("")).toContain("the rate is");
  });
  it("reconstructs both inputs exactly from the segments", () => {
    const a = "Alpha beta gamma delta", b = "Alpha gamma epsilon delta zeta";
    const d = wordDiff(a, b);
    expect(d.filter((s) => s.op !== "ins").map((s) => s.text).join("").replace(/\s+/g, " ").trim()).toBe(a);
    expect(d.filter((s) => s.op !== "del").map((s) => s.text).join("").replace(/\s+/g, " ").trim()).toBe(b);
  });
  it("completely different texts have similarity 0, and huge inputs degrade gracefully", () => {
    expect(wordSimilarity("a b", "c d")).toBe(0);
    const big = Array.from({ length: 2500 }, (_, i) => `w${i}`).join(" ");
    const d = wordDiff(big, big.split(" ").reverse().join(" "));
    expect(d.length).toBeGreaterThan(0);
  });
});

const chunk = (id: string, rank: number): CompareContextChunk => ({ chunk_id: id, rank, doc: "D", page: 1, section: "S", snippet: id });
describe("diffChunks", () => {
  it("splits shared / exclusive chunks and reports rank changes and Jaccard", () => {
    const d = diffChunks([chunk("a", 1), chunk("b", 2), chunk("c", 3)], [chunk("b", 1), chunk("d", 2), chunk("a", 3)]);
    expect(d.rows.map((r) => [r.chunk.chunk_id, r.status, r.rankA, r.rankB])).toEqual([
      ["b", "shared", 2, 1], ["a", "shared", 1, 3], ["d", "only_all_on", null, 2], ["c", "only_current", 3, null]]);
    expect([d.shared, d.onlyCurrent, d.onlyAllOn]).toEqual([2, 1, 1]);
    expect(d.jaccard).toBeCloseTo(2 / 4, 6);
  });
  it("handles empty sides", () => {
    expect(diffChunks([], []).jaccard).toBeNull();
    const d = diffChunks([], [chunk("x", 1)]);
    expect(d.rows[0]!.status).toBe("only_all_on");
    expect(d.jaccard).toBe(0);
  });
});

const rowOf = (over: Partial<CompareRow> = {}): CompareRow => ({
  phase: "current", disabled: { nodes: [], edges: [] }, answer: "", gaps: [], citations: [], citation_warnings: [], context: [], timings: {},
  errors: [], linked_entities: [], iterations: 0, nodes: [], kpis: { recall: null, faithfulness: null, citation_validity: null, er_link_f1: null, er_triple_coverage: null }, ...over });

describe("latency / KPI rows", () => {
  it("computes absolute and relative deltas only from measured values", () => {
    const a = rowOf({ timings: { retrieval_ms: 100, llm_ms: 200, total_ms: 300 } }), b = rowOf({ timings: { retrieval_ms: 150, llm_ms: 200, total_ms: 360, graph_traversal_ms: 10 } });
    const r = Object.fromEntries(latencyRows(a, b).map((x) => [x.key, x]));
    expect(r.retrieval_ms).toMatchObject({ a: 100, b: 150, delta: 50, pct: 0.5 });
    expect(r.llm_ms).toMatchObject({ delta: 0, pct: 0 });
    expect(r.graph_traversal_ms).toMatchObject({ a: null, b: 10, delta: null, pct: null }); // not measured on one side: no fake delta
    expect(r.total_ms!.delta).toBe(60);
  });
  it("explains missing KPIs instead of inventing numbers", () => {
    const rows = Object.fromEntries(kpiRows(rowOf(), rowOf(), { gold: false, scored: false, engine: "graph" }).map((x) => [x.key, x]));
    expect(rows.recall).toMatchObject({ a: null, b: null, delta: null });
    expect(rows.recall!.missing).toMatch(/gold question/);
    expect(rows.faithfulness!.missing).toMatch(/Score faithfulness/);
    expect(rows.context!.missing).toBeUndefined();
    const gold = Object.fromEntries(kpiRows(rowOf(), rowOf(), { gold: true, scored: true, engine: "standard" }).map((x) => [x.key, x]));
    expect(gold.recall!.missing).toBeUndefined();
    expect(gold.er_link_f1!.missing).toBe("graph engine only");
    const graphGold = Object.fromEntries(kpiRows(rowOf(), rowOf(), { gold: true, scored: true, engine: "graph" }).map((x) => [x.key, x]));
    expect(graphGold.er_link_f1!.missing).toBe("no gold entity links for this question"); // shown only when the value is null
  });
  it("takes recall / faithfulness / counts from the rows", () => {
    const a = rowOf({ context: [chunk("a", 1)], kpis: { recall: 0.5, faithfulness: 1, citation_validity: 1, er_link_f1: 0.4, er_triple_coverage: 0, } }),
      b = rowOf({ context: [chunk("a", 1), chunk("b", 2)], iterations: 2, kpis: { recall: 1, faithfulness: 0.8, citation_validity: 1, er_link_f1: 0.9, er_triple_coverage: 1 } });
    const r = Object.fromEntries(kpiRows(a, b, { gold: true, scored: true, engine: "graph" }).map((x) => [x.key, x]));
    expect(r.recall).toMatchObject({ a: 0.5, b: 1, delta: 0.5 });
    expect(r.faithfulness!.delta).toBeCloseTo(-0.2, 6);
    expect(r.context).toMatchObject({ a: 1, b: 2, delta: 1 });
    expect(r.iterations).toMatchObject({ a: 0, b: 2, delta: 2, pct: null });
  });
  it("lists only what the current configuration has switched off", () => {
    const cur = rowOf({ disabled: { nodes: ["graph", "rerank"], edges: ["expand->bm25"] } }), all = rowOf({ phase: "all_on" });
    expect(configDiff(cur, all)).toEqual({ nodes: ["graph", "rerank"], edges: ["expand->bm25"] });
  });
});

import { formatDelta, formatMetric, formatSummary, summaryEntries } from "./format";
import type { MetricRow } from "./diff";

describe("format helpers", () => {
  it("summarises event I/O values", () => {
    expect(formatSummary({ n: 3, top: ["a#1", "b#2"] })).toBe("3 items · top: a#1, b#2");
    expect(formatSummary({ n: 1 })).toBe("1 item");
    expect(formatSummary(["x", "y"])).toBe("x, y");
    expect(formatSummary(Array.from({ length: 9 }, (_, i) => `q${i}`))).toContain("(+3 more)");
    expect(formatSummary([])).toBe("none");
    expect(formatSummary(null)).toBe("—");
    expect(formatSummary("")).toBe("(empty)");
    expect(formatSummary("x".repeat(300)).length).toBe(160);
    expect(formatSummary(2)).toBe("2");
    expect(summaryEntries(undefined)).toEqual([]);
    expect(summaryEntries({ query: "What?", vector_hits: { n: 0 } })).toEqual([["query", "What?"], ["vector_hits", "0 items"]]);
  });
  const m = (over: Partial<MetricRow>): MetricRow => ({ key: "k", label: "L", a: 1, b: 2, delta: 1, pct: 1, unit: "ms", ...over });
  it("formats measured values and never invents missing ones", () => {
    expect(formatMetric(null, "ms")).toBe("—");
    expect(formatMetric(0.5, "ratio")).toBe("50.0%");
    expect(formatMetric(1234, "ms")).toBe("1.23 s");
    expect(formatMetric(3, "count")).toBe("3");
  });
  it("formats deltas with sign, relative change and percentage points", () => {
    expect(formatDelta(m({ a: 100, b: 150, delta: 50, pct: 0.5 }))).toBe("+50 ms (+50%)");
    expect(formatDelta(m({ a: 200, b: 100, delta: -100, pct: -0.5 }))).toBe("−100 ms (−50%)");
    expect(formatDelta(m({ unit: "ratio", a: 0.5, b: 1, delta: 0.5, pct: 1 }))).toBe("+50.0 pp");
    expect(formatDelta(m({ a: 35, b: 24470, delta: 24435, pct: 698.1 }))).toBe("+24.43 s (×699)"); // not "+69842%"
    expect(formatDelta(m({ a: 100, b: 900, delta: 800, pct: 8 }))).toBe("+800 ms (+800%)"); // below 10x: still a percentage
    expect(formatDelta(m({ delta: 0, pct: 0 }))).toBe("no change");
    expect(formatDelta(m({ a: null, b: 3, delta: null, pct: null }))).toBe("—");
    expect(formatDelta(m({ unit: "count", a: 0, b: 2, delta: 2, pct: null }))).toBe("+2");
  });
});
