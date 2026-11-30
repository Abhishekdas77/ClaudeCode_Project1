import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { HyperparamsResponse } from "../api/responses";
import { describeFailure, resetTelemetryStoreForTests, useTelemetryStore } from "./useTelemetryStore";

const HP: HyperparamsResponse = {
  chunk_size: 600, chunk_overlap: 60, hyde_n: 3, graph_hops_k: 2, rrf_alpha: 60, top_k: 5, rerank_top_n: 5, rerank_mode: "none", max_iterations: 2, min_evidence_chunks: 2,
  reindex_required: false, indexed_with: { chunk_size: 600, chunk_overlap: 60 },
  index_state: { state: "ok", chunks: 22, unknown_chunks: 0, values: [{ chunk_size: 600, chunk_overlap: 60 }] },
  defaults: { chunk_size: 600, chunk_overlap: 60, hyde_n: 3, graph_hops_k: 2, rrf_alpha: 60 },
  ranges: { chunk_size: { min: 50, max: 4096 }, chunk_overlap: { min: 0, max: null }, hyde_n: { min: 1, max: 10 }, graph_hops_k: { min: 1, max: 6 }, rrf_alpha: { min: 1, max: 1000 } },
};
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const sse = (frames: [string, unknown][]) => new Response(new ReadableStream({ start(c) { const e = new TextEncoder(); for (const [ev, d] of frames) c.enqueue(e.encode(`event: ${ev}\ndata: ${JSON.stringify(d)}\n\n`)); c.close(); } }), { status: 200, headers: { "content-type": "text/event-stream" } });

interface Call { method: string; url: string; body: unknown }
let calls: Call[];
let handler: (c: Call) => Response | Promise<Response>;
beforeEach(() => {
  calls = [];
  handler = (c) => (c.url.includes("/api/kpis") ? json({ engines: {}, history_runs: 0, benchmark_run: null }) : json(HP));
  vi.stubGlobal("fetch", vi.fn(async (input: Request | string, init?: RequestInit) => {
    const req = typeof input === "string" ? new Request(input, init) : input;
    const text = req.method === "GET" ? "" : await req.clone().text();
    const c: Call = { method: req.method, url: req.url, body: text ? JSON.parse(text) : undefined };
    calls.push(c);
    return handler(c);
  }));
  resetTelemetryStoreForTests();
});
afterEach(() => vi.unstubAllGlobals());
const s = () => useTelemetryStore.getState();
const hpData = () => { const h = s().hp; return h.state === "ok" ? h.data : undefined; };
const kpiData = () => { const k = s().kpis; return k.state === "ok" ? k.data : undefined; };

describe("hyperparameters", () => {
  it("loads the current values, defaults and ranges from the server", async () => {
    await s().loadHyperparams();
    expect(hpData()?.defaults.chunk_size).toBe(600);
  });
  it("sends only what the card changed and adopts the server's answer", async () => {
    await s().loadHyperparams();
    handler = () => json({ ...HP, hyde_n: 5 });
    expect(await s().save("hyde", { hyde_n: 5 })).toBe(true);
    expect(calls.at(-1)).toMatchObject({ method: "PUT", body: { hyde_n: 5 } });
    expect(hpData()?.hyde_n).toBe(5);
    expect(s().saving.hyde).toBe(false);
  });
  it("keeps the old values and shows the server's reason when it refuses", async () => {
    await s().loadHyperparams();
    handler = () => json({ error: { code: "invalid_hyperparams", message: "invalid hyperparameter values", details: [{ loc: ["chunk_overlap"], message: "Value error, chunk_overlap must be smaller than chunk_size" }] } }, 422);
    expect(await s().save("chunking", { chunk_size: 100, chunk_overlap: 200 })).toBe(false);
    expect(hpData()?.chunk_size).toBe(600);
    const err = s().saveError.chunking!;
    expect(err.code).toBe("invalid_hyperparams");
    expect(describeFailure(err)).toBe("chunk_overlap Value error, chunk_overlap must be smaller than chunk_size");
    handler = () => json(HP);
    await s().save("chunking", { chunk_size: 600 });
    expect(s().saveError.chunking).toBeUndefined(); // the next attempt clears the old error
  });
  it("reports an unreachable server without losing the loaded values", async () => {
    await s().loadHyperparams();
    handler = () => { throw new TypeError("Failed to fetch"); };
    expect(await s().save("rrf", { rrf_alpha: 30 })).toBe(false);
    expect(s().saveError.rrf?.code).toBe("network");
    expect(s().hp.state).toBe("ok");
  });
  it("describeFailure falls back to the plain message", () => {
    expect(describeFailure({ code: "x", message: "boom" })).toBe("boom");
  });
});

describe("kpis", () => {
  it("requests the chosen trend length and refreshes when it changes", async () => {
    await s().loadKpis();
    expect(calls.at(-1)!.url).toContain("n=30");
    s().setN(10);
    await new Promise((r) => setTimeout(r, 10));
    expect(calls.at(-1)!.url).toContain("n=10");
  });
  it("a failed refresh keeps the last good numbers; a failed first load shows the error", async () => {
    handler = () => json({ error: { code: "internal_error", message: "boom" } }, 500);
    await s().loadKpis();
    expect(s().kpis.state).toBe("error");
    handler = () => json({ engines: {}, history_runs: 3, benchmark_run: null });
    await s().loadKpis();
    expect(kpiData()?.history_runs).toBe(3);
    expect(s().kpisAt).not.toBeNull();
    const fetched = s().kpisAt;
    handler = () => json({ error: { code: "internal_error", message: "boom" } }, 500);
    await s().loadKpis();
    expect(kpiData()?.history_runs).toBe(3);
    expect(s().kpisRefreshError?.code).toBe("internal_error"); // the screen can say the numbers are stale...
    expect(s().kpisAt).toBe(fetched); // ...and from when they are
    handler = () => json({ engines: {}, history_runs: 4, benchmark_run: null });
    await s().loadKpis();
    expect(s().kpisRefreshError).toBeNull(); // recovered: no stale notice
    expect(kpiData()?.history_runs).toBe(4);
  });
});

describe("re-index", () => {
  const steps = (): [string, unknown][] => [1, 2, 3, 4, 5, 6].map((n) => ["step", { step: n, name: "x", status: "done", done: null, total: null, detail: {} }] as [string, unknown]);
  it("asks for confirmation first, and only a confirmed start calls the server", async () => {
    s().askReindex(true);
    expect(s().reindex.activity).toBe("confirm");
    expect(calls.filter((c) => c.url.endsWith("/reindex"))).toHaveLength(0);
    s().askReindex(false);
    expect(s().reindex.activity).toBe("idle");
  });
  it("follows the six steps, keeps the result, and refreshes the settings and KPIs afterwards", async () => {
    handler = (c) => (c.url.endsWith("/reindex") ? sse([...steps(), ["done", { chunks: 60, entities: 90, relations: 40, reindexed_documents: 12, changed_files: ["a.pdf"], extractor: "heuristic-v1" }]]) : c.url.includes("/api/kpis") ? json({ engines: {}, history_runs: 0, benchmark_run: null }) : json(HP));
    await s().startReindex();
    const r = s().reindex;
    expect(r.activity).toBe("done");
    expect(r.steps.every((x) => x.status === "done")).toBe(true);
    expect(r.result).toMatchObject({ chunks: 60, reindexed_documents: 12, changed_files: ["a.pdf"] });
    await new Promise((r2) => setTimeout(r2, 10));
    expect(calls.some((c) => c.url.endsWith("/api/hyperparams"))).toBe(true);
    expect(calls.some((c) => c.url.includes("/api/kpis"))).toBe(true);
  });
  it("shows the missing files when the server refuses to touch the index", async () => {
    handler = (c) => (c.url.endsWith("/reindex") ? json({ error: { code: "sources_missing", message: "cannot re-index: some original files no longer exist", details: { missing: ["a.pdf", "b.docx"] } } }, 409) : json(HP));
    await s().startReindex();
    const r = s().reindex;
    expect(r.activity).toBe("error");
    expect(r.error).toMatchObject({ code: "sources_missing", details: { missing: ["a.pdf", "b.docx"] } });
    expect(r.error?.hint).toMatch(/not changed/);
  });
  it("marks the step that failed mid-stream", async () => {
    handler = (c) => (c.url.endsWith("/reindex") ? sse([["step", { step: 1, name: "ingestion", status: "done", done: 1, total: 1, detail: {} }], ["step", { step: 2, name: "chunk_and_extract", status: "running", done: 2, total: 9, detail: {} }], ["error", { code: "ingest_failed", message: "embedder down" }]]) : json(HP));
    await s().startReindex();
    const r = s().reindex;
    expect(r.activity).toBe("error");
    expect(r.steps.map((x) => x.status)).toEqual(["done", "error", "pending", "pending", "pending", "pending"]);
    expect(r.error?.message).toBe("embedder down");
  });
  it("reports a stream that ends without a result", async () => {
    handler = (c) => (c.url.endsWith("/reindex") ? sse([["step", { step: 1, name: "ingestion", status: "running", done: 0, total: 3, detail: {} }]]) : json(HP));
    await s().startReindex();
    expect(s().reindex).toMatchObject({ activity: "error", error: { code: "stream_ended" } });
  });
  it("cannot start twice or be dismissed while running", async () => {
    useTelemetryStore.setState({ reindex: { activity: "running", steps: [] as never } });
    s().askReindex(false);
    expect(s().reindex.activity).toBe("running");
    await s().startReindex();
    expect(calls.filter((c) => c.url.endsWith("/reindex"))).toHaveLength(0);
  });
});
