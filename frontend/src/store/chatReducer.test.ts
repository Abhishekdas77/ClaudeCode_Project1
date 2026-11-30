import { describe, expect, it } from "vitest";
import { applyNodeEvent, formatMs, latencyBuckets, nodeLabel } from "./chatReducer";

const ev = (node: string, status: "started" | "ok" | "skipped" | "error", duration_ms?: number) => ({ node, engine: "graph", status, duration_ms });

describe("chat reducer helpers", () => {
  it("one entry per node, in first-seen order; finish replaces start", () => {
    let n = applyNodeEvent([], ev("expand", "started"));
    n = applyNodeEvent(n, ev("vector", "started"));
    n = applyNodeEvent(n, ev("expand", "ok", 3));
    expect(n).toEqual([{ node: "expand", status: "ok", duration_ms: 3 }, { node: "vector", status: "started", duration_ms: undefined }]);
  });

  it("a repeated node (graph hop cycle) restarts instead of duplicating", () => {
    let n = applyNodeEvent([], ev("graph", "ok", 10));
    n = applyNodeEvent(n, ev("graph", "started"));
    expect(n).toHaveLength(1);
    expect(n[0]!.status).toBe("started");
  });

  it("labels known nodes and humanises unknown ones", () => {
    expect(nodeLabel("bm25")).toBe("BM25 search");
    expect(nodeLabel("some_new_node")).toBe("Some new node");
  });

  it("only reports buckets that were measured", () => {
    const { buckets, total } = latencyBuckets({ retrieval_ms: 12.3, llm_ms: 2, total_ms: 15, "node:x": 5 });
    expect(buckets.map((b) => b.key)).toEqual(["retrieval_ms", "llm_ms"]);
    expect(total).toBe(15);
    expect(latencyBuckets({})).toEqual({ buckets: [], total: null });
  });

  it("formats durations", () => {
    expect([formatMs(0.42), formatMs(9.96), formatMs(310.6), formatMs(1218), formatMs(18934)]).toEqual(["0.4 ms", "10.0 ms", "311 ms", "1.22 s", "18.93 s"]);
  });
});
