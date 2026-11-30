import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_FORM, resetBenchmarkStoreForTests, selection, useBenchmarkStore, type GoldQ } from "./useBenchmarkStore";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const sse = (frames: [string, unknown][]) => new Response(new ReadableStream({ start(c) { const e = new TextEncoder(); for (const [ev, d] of frames) c.enqueue(e.encode(`event: ${ev}\ndata: ${JSON.stringify(d)}\n\n`)); c.close(); } }), { status: 200, headers: { "content-type": "text/event-stream" } });
interface Call { method: string; url: string; body: unknown }
let calls: Call[];
let handler: (c: Call) => Response | Promise<Response>;
const RUN = { run_id: "r1", created_at: "t", config: { engines: ["standard"], n_questions: 1, qids: ["T1"], llm_mode: "llm" }, results: [] };
const GOLD: GoldQ[] = [
  { qid: "T1", question: "a", practice_area: "tax", type: "simple_keyword" }, { qid: "T2", question: "b", practice_area: "tax", type: "multi_hop" },
  { qid: "G1", question: "c", practice_area: "grc", type: "multi_hop" }, { qid: "D1", question: "d", practice_area: "deal", type: "vocab_mismatch" },
];
beforeEach(() => {
  calls = [];
  handler = () => json({});
  vi.stubGlobal("fetch", vi.fn(async (input: Request | string, init?: RequestInit) => {
    const req = typeof input === "string" ? new Request(input, init) : input;
    const text = req.method === "GET" ? "" : await req.clone().text();
    const c: Call = { method: req.method, url: req.url, body: text ? JSON.parse(text) : undefined };
    calls.push(c);
    return handler(c);
  }));
  resetBenchmarkStoreForTests();
});
afterEach(() => vi.unstubAllGlobals());
const s = () => useBenchmarkStore.getState();

describe("selection", () => {
  it("counts the questions a form selects and how many will run", () => {
    const f = { ...DEFAULT_FORM(), limit: null };
    expect(selection(f, GOLD)).toEqual({ matching: 4, running: 4 });
    expect(selection({ ...f, areas: ["tax"] }, GOLD)).toEqual({ matching: 2, running: 2 });
    expect(selection({ ...f, types: ["multi_hop"] }, GOLD)).toEqual({ matching: 2, running: 2 });
    expect(selection({ ...f, areas: ["deal"], types: ["multi_hop"] }, GOLD)).toEqual({ matching: 0, running: 0 });
    expect(selection({ ...f, limit: 3 }, GOLD)).toEqual({ matching: 4, running: 3 });
    expect(selection({ ...f, limit: 10 }, GOLD).running).toBe(4); // a limit above the pool changes nothing
    expect(selection({ ...f, areas: [] }, GOLD).matching).toBe(0);
  });
});

describe("loading", () => {
  it("loads runs, the reference expectations and gold questions", async () => {
    handler = (c) => c.url.includes("/results") ? json({ runs: [{ run_id: "r1" }] }) : c.url.includes("/reference") ? json({ kind: "reference_expectation", latency_ms: { standard: 450 } }) : json({ available: true, questions: GOLD });
    await Promise.all([s().loadRuns(), s().loadReference(), s().loadGold()]);
    const runs = s().runs;
    expect(runs.state === "ok" ? runs.data[0]!.run_id : null).toBe("r1");
    expect(s().reference.data?.latency_ms.standard).toBe(450);
    expect(s().gold.questions).toHaveLength(4);
  });
  it("a missing reference file is not an error: the tab simply has nothing to compare with", async () => {
    handler = () => json({ error: { code: "reference_not_found", message: "none" } }, 404);
    await s().loadReference();
    expect(s().reference.state).toBe("missing");
    handler = () => json({ error: { code: "internal_error", message: "boom" } }, 500);
    resetBenchmarkStoreForTests();
    await s().loadReference();
    expect(s().reference.state).toBe("error");
  });
  it("gold questions can be unavailable", async () => {
    handler = () => json({ available: false, questions: [] });
    await s().loadGold();
    expect(s().gold.state).toBe("unavailable");
  });
  it("opens a run with its per-question detail, and refuses one that is still running", async () => {
    handler = () => json(RUN);
    await s().selectRun("r1");
    expect(calls.at(-1)!.url).toContain("/api/benchmark/results/r1");
    expect(calls.at(-1)!.url).toContain("detail=true");
    expect(s().selected).toMatchObject({ runId: "r1", state: "ok" });
    handler = () => json({ run_id: "r2", status: "running", progress: null }, 202);
    await s().selectRun("r2");
    expect(s().selected).toMatchObject({ runId: "r2", state: "error", error: { code: "run_in_progress" } });
    handler = () => json({ error: { code: "run_not_found", message: "no results" } }, 404);
    await s().selectRun("zzz");
    expect(s().selected.error?.code).toBe("run_not_found");
  });
  it("a slow older selection cannot overwrite a newer one", async () => {
    let release!: () => void;
    handler = async (c) => { if (c.url.includes("/results/slow")) await new Promise<void>((r) => (release = r)); return json({ ...RUN, run_id: c.url.includes("slow") ? "slow" : "fast" }); };
    const first = s().selectRun("slow");
    await s().selectRun("fast");
    release();
    await first;
    expect(s().selected).toMatchObject({ runId: "fast", state: "ok" });
  });
});

describe("running a live benchmark", () => {
  const frames = (): [string, unknown][] => [
    ["progress", { message: "started", done: 0, total: 6, run_id: "run-1" }], ["progress", { message: "[1/6] T1 standard", done: 1, total: 6, run_id: "run-1" }], ["progress", { message: "[2/6] T1 hyde", done: 2, total: 6, run_id: "run-1" }],
    ["done", { run_id: "run-1", path: "run-1.json", n_questions: 2, duration_s: 3, llm_mode: "llm" }]];
  it("sends only the filters that narrow the selection, streams progress, then opens the result", async () => {
    useBenchmarkStore.setState({ gold: { state: "ok", questions: GOLD }, form: { areas: ["tax", "grc"], types: ["multi_hop"], limit: 5, warmup: 0 } });
    handler = (c) => c.url.includes("/run?stream") ? sse(frames()) : c.url.includes("/results/run-1") ? json({ ...RUN, run_id: "run-1" }) : c.url.endsWith("/results") ? json({ runs: [{ run_id: "run-1" }] }) : json({});
    await s().startRun();
    expect(calls.find((c) => c.url.includes("/run?stream"))!.body).toEqual({ practice_areas: ["tax", "grc"], question_types: ["multi_hop"], limit: 5, warmup: 0 });
    expect(s().live).toMatchObject({ activity: "done", runId: "run-1", done: 2, total: 6 });
    expect(s().live.log).toEqual(["started", "[1/6] T1 standard", "[2/6] T1 hyde"]);
    expect(s().selected).toMatchObject({ runId: "run-1", state: "ok" });
    expect(s().runs.state).toBe("ok");
  });
  it("omits filters that select everything and a limit of 'all'", async () => {
    useBenchmarkStore.setState({ gold: { state: "ok", questions: GOLD }, form: { ...DEFAULT_FORM(), limit: null } });
    handler = (c) => c.url.includes("/run?stream") ? sse([["done", { run_id: "x" }]]) : json({ runs: [], ...RUN });
    await s().startRun();
    expect(calls.find((c) => c.url.includes("/run?stream"))!.body).toEqual({ warmup: 1 });
  });
  it("does not start when the selection matches no question", async () => {
    useBenchmarkStore.setState({ gold: { state: "ok", questions: GOLD }, form: { ...DEFAULT_FORM(), areas: ["deal"], types: ["multi_hop"] } });
    await s().startRun();
    expect(s().live).toMatchObject({ activity: "error", error: { code: "no_questions" } });
    expect(calls.filter((c) => c.url.includes("/run"))).toHaveLength(0);
  });
  it("shows the server's refusals (a run is already going; no LLM)", async () => {
    handler = () => json({ error: { code: "benchmark_running", message: "a benchmark is already running" } }, 409);
    await s().startRun();
    expect(s().live).toMatchObject({ activity: "error", error: { code: "benchmark_running" } });
    handler = () => json({ error: { code: "llm_not_configured", message: "No LLM is configured" } }, 503);
    await s().startRun();
    expect(s().live.error?.code).toBe("llm_not_configured");
  });
  it("reports a failure inside the stream, and a stream that just ends", async () => {
    handler = () => sse([["progress", { message: "started", done: 0, total: 3, run_id: "r" }], ["error", { code: "benchmark_failed", message: "ValueError: bad gold" }]]);
    await s().startRun();
    expect(s().live).toMatchObject({ activity: "error", error: { code: "benchmark_failed" }, total: 3 });
    handler = () => sse([["progress", { message: "started", done: 0, total: 3, run_id: "r" }]]);
    await s().startRun();
    expect(s().live.error).toMatchObject({ code: "stream_ended" });
    expect(s().live.error!.message).toMatch(/may still be running on the server/);
  });
  it("cannot start a second run while one is running, and keeps only the latest log lines", async () => {
    useBenchmarkStore.setState({ live: { activity: "running", done: 0, total: 1, log: [] } });
    await s().startRun();
    expect(calls).toHaveLength(0);
    useBenchmarkStore.setState({ live: { activity: "idle", done: 0, total: 0, log: [] } });
    handler = () => sse([...Array.from({ length: 60 }, (_, i): [string, unknown] => ["progress", { message: `m${i}`, done: i, total: 60, run_id: "r" }]), ["done", { run_id: "r" }]]);
    await s().startRun();
    expect(s().live.log).toHaveLength(40);
    expect(s().live.log.at(-1)).toBe("m59");
  });
});
