import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { EngineTopology, GoldQuestionRef } from "../api/responses";
import { resetWorkflowStoreForTests, useWorkflowStore } from "./useWorkflowStore";

const edge = (s: string, t: string, toggleable = true, conditional = false) => ({ id: `${s}->${t}`, source: s, target: t, conditional, toggleable, enabled: true });
const node = (id: string) => ({ id, label: id, kind: "retrieval" as const, enabled: true });
const TOPO: EngineTopology = {
  engine: "graph", entry: "expand", cycle: true, nodes: ["expand", "vector", "fuse"].map(node),
  edges: [edge("expand", "vector"), edge("vector", "fuse"), edge("fuse", "rerank", false)],
};
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const sse = (frames: [string, unknown][]) =>
  new Response(new ReadableStream({ start(c) { const e = new TextEncoder(); for (const [ev, d] of frames) c.enqueue(e.encode(`event: ${ev}\ndata: ${JSON.stringify(d)}\n\n`)); c.close(); } }),
    { status: 200, headers: { "content-type": "text/event-stream" } });

interface Call { method: string; url: string; body: unknown }
let calls: Call[];
let handler: (c: Call) => Response | Promise<Response>;
beforeEach(() => {
  calls = [];
  handler = (c) => (c.url.endsWith("/api/workflow") ? json({ engines: { graph: TOPO }, toggles: { nodes: {}, edges: {} } }) : json({}));
  vi.stubGlobal("fetch", vi.fn(async (input: Request | string, init?: RequestInit) => {
    const req = typeof input === "string" ? new Request(input, init) : input; // openapi-fetch passes a Request, postStream a URL + init
    const c: Call = { method: req.method, url: req.url, body: req.method === "POST" ? await req.clone().json() : undefined };
    calls.push(c);
    return handler(c);
  }));
  resetWorkflowStoreForTests();
});
afterEach(() => vi.unstubAllGlobals());
const posts = (suffix: string) => calls.filter((c) => c.method === "POST" && c.url.endsWith(suffix));
const settle = () => new Promise((r) => setTimeout(r, 20));

describe("toggles", () => {
  it("loads the DAG definitions and the server's toggle state", async () => {
    handler = () => json({ engines: { graph: TOPO }, toggles: { nodes: { rerank: false }, edges: { "expand->bm25": false } } });
    await useWorkflowStore.getState().loadWorkflow();
    const s = useWorkflowStore.getState();
    expect(s.load.state).toBe("ok");
    expect(s.toggles).toEqual({ nodes: { rerank: false }, edges: { "expand->bm25": false } });
  });

  it("applies a node toggle immediately, sends it, and adopts the server's answer", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    handler = (c) => (c.url.endsWith("/toggle") ? json({ nodes: { vector: false }, edges: {} }) : json({}));
    useWorkflowStore.getState().toggleNode("vector");
    expect(useWorkflowStore.getState().toggles.nodes.vector).toBe(false); // optimistic
    await settle();
    expect(posts("/toggle")[0]!.body).toEqual({ node: "vector", enabled: false });
    expect(useWorkflowStore.getState().toggles.nodes).toEqual({ vector: false });
    useWorkflowStore.getState().toggleNode("vector");
    await settle();
    expect(posts("/toggle")[1]!.body).toEqual({ node: "vector", enabled: true });
  });

  it("rolls back and reports when the server refuses", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    handler = () => json({ error: { code: "unknown_node", message: "unknown node 'zzz'" } }, 404);
    useWorkflowStore.getState().toggleNode("zzz");
    expect(useWorkflowStore.getState().toggles.nodes.zzz).toBe(false);
    await settle();
    const s = useWorkflowStore.getState();
    expect(s.toggles.nodes.zzz).toBeUndefined();
    expect(s.toggleError?.code).toBe("unknown_node");
  });

  it("sends rapid toggles one after another, in click order", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    const order: string[] = [];
    let release!: () => void;
    handler = async (c) => {
      if (!c.url.endsWith("/toggle")) return json({});
      order.push(JSON.stringify(c.body));
      if (order.length === 1) await new Promise<void>((r) => (release = r)); // the first request is slow
      return json({ nodes: { vector: false, fuse: false }, edges: {} });
    };
    useWorkflowStore.getState().toggleNode("vector");
    useWorkflowStore.getState().toggleNode("fuse");
    await settle();
    expect(order).toHaveLength(1); // the second waits for the first
    release();
    await settle();
    expect(order.map((o) => JSON.parse(o).node)).toEqual(["vector", "fuse"]);
  });

  it("does not even send a toggle for an edge the backend cannot cut", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.getState().toggleEdge("fuse->rerank");
    await settle();
    expect(posts("/toggle")).toHaveLength(0);
    expect(useWorkflowStore.getState().toggleError?.code).toBe("edge_not_toggleable");
    handler = () => json({ nodes: {}, edges: { "expand->vector": false } });
    useWorkflowStore.getState().toggleEdge("expand->vector");
    await settle();
    expect(posts("/toggle")[0]!.body).toEqual({ edge: "expand->vector", enabled: false });
  });

  it("reset sends reset:true and clears everything", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.setState({ toggles: { nodes: { vector: false }, edges: { "expand->vector": false } } });
    handler = () => json({ nodes: {}, edges: {} });
    useWorkflowStore.getState().resetToggles();
    await settle();
    expect(posts("/toggle")[0]!.body).toEqual({ reset: true });
    expect(useWorkflowStore.getState().toggles).toEqual({ nodes: {}, edges: {} });
  });
});

const NODE = (node: string, status: string, extra: object = {}) => ({ node, engine: "graph", status, ...extra });
describe("running a query", () => {
  const frames = (): [string, unknown][] => [
    ["node", NODE("expand", "started", { input: { query: "q" } })], ["node", NODE("expand", "ok", { duration_ms: 4 })],
    ["node", NODE("vector", "started")], ["node", NODE("vector", "ok", { duration_ms: 9, output: { vector_hits: { n: 3 } } })],
    ["result", { engine: "graph", answer: "A", citations: [], gaps: [], timings: { total_ms: 13 }, effective: { selection_applied: false } }], ["done", {}],
  ];
  it("animates from node events and keeps the final result", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    handler = (c) => (c.url.endsWith("/chat/stream") ? sse(frames()) : json({}));
    useWorkflowStore.getState().setQuery("What is the TDS rate?");
    await useWorkflowStore.getState().runQuery("graph", "tax");
    const s = useWorkflowStore.getState();
    expect(posts("/chat/stream")[0]!.body).toEqual({ query: "What is the TDS rate?", practice_area: "tax", engine: "graph" });
    expect(s.run.activity).toBe("done");
    expect(s.run.result?.answer).toBe("A");
    expect(s.trace.nodeRuns.expand![0]).toMatchObject({ status: "ok", duration_ms: 4 });
    expect(s.trace.nodeRuns.vector![0]!.output).toEqual({ vector_hits: { n: 3 } });
    expect(s.trace.edgeTaken["expand->vector"]).toBe(1);
  });
  it("reports an engine error event and a stream that ends without an answer", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.getState().setQuery("q");
    handler = () => sse([["node", NODE("expand", "started")], ["error", { code: "engine_failed", message: "boom" }]]);
    await useWorkflowStore.getState().runQuery("graph", "tax");
    expect(useWorkflowStore.getState().run).toMatchObject({ activity: "error", error: { code: "engine_failed" } });
    handler = () => sse([["node", NODE("expand", "started")]]);
    await useWorkflowStore.getState().runQuery("graph", "tax");
    expect(useWorkflowStore.getState().run).toMatchObject({ activity: "error", error: { code: "stream_ended" } });
  });
  it("shows an HTTP error (no LLM) and ignores blank queries", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.getState().setQuery("   ");
    await useWorkflowStore.getState().runQuery("graph", "tax");
    expect(calls.filter((c) => c.url.endsWith("/chat/stream"))).toHaveLength(0);
    useWorkflowStore.getState().setQuery("q");
    handler = () => json({ error: { code: "llm_not_configured", message: "No LLM is configured" } }, 503);
    await useWorkflowStore.getState().runQuery("graph", "tax");
    expect(useWorkflowStore.getState().run).toMatchObject({ activity: "error", error: { code: "llm_not_configured" } });
  });
});

describe("compare variations", () => {
  const row = (phase: string, disabled: string[]) => ({ phase, disabled: { nodes: disabled, edges: [] }, answer: phase, gaps: [], citations: [], citation_warnings: [], context: [], timings: { total_ms: 10 }, errors: [], linked_entities: [], iterations: 0, nodes: [], kpis: { recall: null, faithfulness: null, citation_validity: null, er_link_f1: null, er_triple_coverage: null } });
  const gold: GoldQuestionRef[] = [{ qid: "T-01", question: "What is the rate?", practice_area: "tax", type: "simple_keyword" }];

  it("collects both phases, resetting the live trace at each phase start", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    handler = () => sse([
      ["phase", { name: "current", index: 1, of: 2, disabled: { nodes: ["graph"], edges: [] } }], ["node", NODE("graph", "started")], ["node", NODE("graph", "skipped", { duration_ms: 0 })], ["result", row("current", ["graph"])],
      ["phase", { name: "all_on", index: 2, of: 2, disabled: { nodes: [], edges: [] } }], ["node", NODE("expand", "started")], ["result", row("all_on", [])],
      ["done", { identical: false, engine: "graph", qid: null, practice_area: "tax", scored_faithfulness: false, judge: null }]]);
    useWorkflowStore.getState().setQuery("free text question");
    await useWorkflowStore.getState().compareVariations("graph", "tax");
    const s = useWorkflowStore.getState();
    expect(posts("/workflow/compare")[0]!.body).toEqual({ query: "free text question", engine: "graph", practice_area: "tax", score: false });
    expect(s.compare.activity).toBe("done");
    expect(Object.keys(s.compare.rows)).toEqual(["current", "all_on"]);
    expect(s.compare.done?.identical).toBe(false);
    expect(Object.keys(s.trace.nodeRuns)).toEqual(["expand"]); // the all-on phase's trace replaced the first phase's
  });
  it("sends the gold qid when the query is exactly a gold question, and the score flag", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.setState({ gold: { state: "ok", questions: gold } });
    handler = () => sse([["done", { identical: true, engine: "graph", qid: "T-01", practice_area: "tax", scored_faithfulness: true, judge: "llm" }]]);
    useWorkflowStore.getState().setQuery("What is the rate?");
    useWorkflowStore.getState().setScore(true);
    await useWorkflowStore.getState().compareVariations("graph", "grc");
    expect(posts("/workflow/compare")[0]!.body).toEqual({ qid: "T-01", engine: "graph", practice_area: "grc", score: true });
    useWorkflowStore.getState().setQuery("What is the rate? (edited)");
    await useWorkflowStore.getState().compareVariations("graph", "grc");
    expect(posts("/workflow/compare")[1]!.body).toMatchObject({ query: "What is the rate? (edited)" });
    expect(posts("/workflow/compare")[1]!.body).not.toHaveProperty("qid");
  });
  it("reports server refusals and mid-stream failures", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.getState().setQuery("q");
    handler = () => json({ error: { code: "compare_running", message: "a comparison is already running" } }, 409);
    await useWorkflowStore.getState().compareVariations("graph", "tax");
    expect(useWorkflowStore.getState().compare).toMatchObject({ activity: "error", error: { code: "compare_running" } });
    handler = () => sse([["phase", { name: "current", index: 1, of: 2, disabled: { nodes: [], edges: [] } }], ["error", { code: "compare_failed", message: "RuntimeError: boom" }]]);
    await useWorkflowStore.getState().compareVariations("graph", "tax");
    expect(useWorkflowStore.getState().compare).toMatchObject({ activity: "error", error: { code: "compare_failed" } });
  });
  it("does not start while another run is in progress", async () => {
    await useWorkflowStore.getState().loadWorkflow();
    useWorkflowStore.setState({ run: { activity: "running" }, query: "q" });
    await useWorkflowStore.getState().compareVariations("graph", "tax");
    expect(calls.filter((c) => c.url.endsWith("/workflow/compare"))).toHaveLength(0);
  });
});
