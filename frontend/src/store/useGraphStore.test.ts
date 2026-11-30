import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GraphLinkData, GraphNodeData, GraphPayload } from "../api/responses";
import { resetGraphStoreForTests, useGraphStore } from "./useGraphStore";

const node = (id: string): GraphNodeData => ({ id, label: id, type: "Clause", aliases: [], degree: 1, doc_ids: [], chunk_count: 1, community: 0, practice_areas: ["tax"] });
const link = (id: string, s: string, t: string): GraphLinkData => ({ id, source: s, target: t, predicate: "REFERS_TO", confidence: 1, evidence_chunk_ids: [] });
// a - b - c - d
const payload = (sel = { node_ids: [] as string[], edge_ids: [] as string[], apply_to_retrieval: true }): GraphPayload => ({
  nodes: ["a", "b", "c", "d"].map(node), links: [link("l1", "a", "b"), link("l2", "b", "c"), link("l3", "c", "d")], truncated: false, stats: {}, selection: sel,
});

interface Call { method: string; url: string; body: unknown }
let calls: Call[];
let respond: (c: Call) => Response | Promise<Response>;
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

beforeEach(() => {
  vi.useFakeTimers();
  calls = [];
  respond = (c) => (c.url.includes("/api/graph/selection") ? json({ ok: true }) : json(payload()));
  vi.stubGlobal("fetch", vi.fn(async (req: Request) => {
    const c: Call = { method: req.method, url: req.url, body: req.method === "POST" ? await req.clone().json() : undefined };
    calls.push(c);
    return respond(c);
  }));
  resetGraphStoreForTests();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const posts = () => calls.filter((c) => c.method === "POST");
const ready = async (sel?: Parameters<typeof payload>[0]) => {
  respond = (c) => (c.url.includes("/api/graph/selection") ? json({ ok: true }) : json(payload(sel)));
  await useGraphStore.getState().loadGraph();
};

describe("graph store: selection -> POST /graph/selection", () => {
  it("debounces rapid toggles into ONE request carrying the final selection", async () => {
    await ready();
    const s = useGraphStore.getState();
    s.toggleNode("a"); s.toggleNode("b"); s.toggleNode("c"); s.toggleNode("b"); // a, c remain
    expect(posts()).toHaveLength(0);
    expect(useGraphStore.getState().sync.state).toBe("saving");
    await vi.advanceTimersByTimeAsync(300);
    expect(posts()).toHaveLength(1);
    expect(posts()[0]!.body).toEqual({ node_ids: ["a", "c"], edge_ids: [], apply_to_retrieval: true });
    expect(useGraphStore.getState().sync.state).toBe("saved");
  });

  it("sends nodes and edges separately; clear sends empty lists (not 'nothing')", async () => {
    await ready();
    const s = useGraphStore.getState();
    s.toggleNode("a"); s.toggleEdge("l1");
    await vi.advanceTimersByTimeAsync(300);
    expect(posts().at(-1)!.body).toEqual({ node_ids: ["a"], edge_ids: ["l1"], apply_to_retrieval: true });
    s.clearSelection();
    await vi.advanceTimersByTimeAsync(300);
    expect(posts().at(-1)!.body).toEqual({ node_ids: [], edge_ids: [], apply_to_retrieval: true });
    expect(useGraphStore.getState().selNodes.size + useGraphStore.getState().selEdges.size).toBe(0);
  });

  it("select all picks every node of the CURRENT view and leaves edges to follow from the nodes", async () => {
    await ready();
    useGraphStore.getState().selectAll();
    await vi.advanceTimersByTimeAsync(300);
    expect(posts().at(-1)!.body).toEqual({ node_ids: ["a", "b", "c", "d"], edge_ids: [], apply_to_retrieval: true });
  });

  it("select neighbourhood expands k hops from the selection, or from the focused node when nothing is selected", async () => {
    await ready();
    const s = useGraphStore.getState();
    s.selectNeighbourhood(); // no seeds: nothing happens
    await vi.advanceTimersByTimeAsync(300);
    expect(posts()).toHaveLength(0);
    s.setFocus({ kind: "node", id: "a" }); s.setHops(2);
    s.selectNeighbourhood();
    expect([...useGraphStore.getState().selNodes].sort()).toEqual(["a", "b", "c"]);
    s.setHops(1); s.clearSelection(); s.toggleNode("d");
    s.selectNeighbourhood(); // seeds = selection (d), not the focus
    expect([...useGraphStore.getState().selNodes].sort()).toEqual(["c", "d"]);
    await vi.advanceTimersByTimeAsync(300);
    expect(posts().at(-1)!.body).toMatchObject({ node_ids: expect.arrayContaining(["c", "d"]), edge_ids: [] });
  });

  it("clamps the hop count to 1..6", () => {
    const s = useGraphStore.getState();
    s.setHops(0); expect(useGraphStore.getState().hops).toBe(1);
    s.setHops(99); expect(useGraphStore.getState().hops).toBe(6);
    s.setHops(Number.NaN); expect(useGraphStore.getState().hops).toBe(1);
  });

  it("reports a failed sync (also for an empty selection) and Retry resends the same selection", async () => {
    await ready();
    respond = (c) => (c.url.includes("/api/graph/selection") ? json({ error: { code: "unknown_ids", message: "selection references nodes that are not in the graph" } }, 422) : json(payload()));
    useGraphStore.getState().clearSelection();
    await vi.advanceTimersByTimeAsync(300);
    const st = useGraphStore.getState().sync;
    expect(st.state).toBe("error");
    expect(st.state === "error" && st.error.code).toBe("unknown_ids");
    respond = () => json({ ok: true });
    useGraphStore.getState().retrySync();
    await vi.advanceTimersByTimeAsync(300);
    expect(useGraphStore.getState().sync.state).toBe("saved");
    expect(posts()).toHaveLength(2);
  });

  it("a slow older response cannot overwrite the status of a newer request", async () => {
    await ready();
    let releaseFirst!: () => void;
    let n = 0;
    respond = (c) => {
      if (!c.url.includes("/api/graph/selection")) return json(payload());
      return n++ === 0 ? new Promise<Response>((res) => (releaseFirst = () => res(json({ error: { code: "x", message: "old failure" } }, 500)))) : json({ ok: true });
    };
    const s = useGraphStore.getState();
    s.toggleNode("a");
    await vi.advanceTimersByTimeAsync(300); // request 1 in flight (held)
    s.toggleNode("b");
    await vi.advanceTimersByTimeAsync(300); // request 2 completes
    expect(useGraphStore.getState().sync.state).toBe("saved");
    releaseFirst();
    await vi.advanceTimersByTimeAsync(10);
    expect(useGraphStore.getState().sync.state).toBe("saved"); // the old failure is ignored
  });

  it("toggling 'apply to retrieval' is sent too", async () => {
    await ready();
    useGraphStore.getState().toggleNode("a");
    useGraphStore.getState().setApplyToRetrieval(false);
    await vi.advanceTimersByTimeAsync(300);
    expect(posts().at(-1)!.body).toEqual({ node_ids: ["a"], edge_ids: [], apply_to_retrieval: false });
  });
});

describe("graph store: loading", () => {
  it("adopts the server's selection on the first load only (a view-filter change must not discard local edits)", async () => {
    await ready({ node_ids: ["b"], edge_ids: [], apply_to_retrieval: false });
    expect([...useGraphStore.getState().selNodes]).toEqual(["b"]);
    expect(useGraphStore.getState().applyToRetrieval).toBe(false);
    useGraphStore.getState().toggleNode("c");
    respond = () => json(payload({ node_ids: ["zzz"], edge_ids: [], apply_to_retrieval: true }));
    await useGraphStore.getState().loadGraph();
    expect([...useGraphStore.getState().selNodes].sort()).toEqual(["b", "c"]);
  });

  it("requests the practice-area filter and the node limit, and keeps the selection across a filter change", async () => {
    await ready();
    useGraphStore.getState().toggleNode("a");
    useGraphStore.getState().setArea("tax");
    await vi.advanceTimersByTimeAsync(10);
    const get = calls.filter((c) => c.method === "GET").at(-1)!;
    expect(get.url).toContain("practice_area=tax");
    expect(get.url).toContain("limit=5000");
    expect(useGraphStore.getState().selNodes.has("a")).toBe(true);
  });

  it("surfaces a load failure with a retryable error", async () => {
    respond = () => json({ error: { code: "internal_error", message: "boom" } }, 500);
    await useGraphStore.getState().loadGraph();
    const l = useGraphStore.getState().load;
    expect(l.state).toBe("error");
    respond = () => json(payload());
    await useGraphStore.getState().loadGraph();
    expect(useGraphStore.getState().load.state).toBe("ok");
  });

  it("drops a focus that is no longer in the view", async () => {
    await ready();
    useGraphStore.getState().setFocus({ kind: "node", id: "zzz" });
    await useGraphStore.getState().loadGraph();
    expect(useGraphStore.getState().focus).toBeNull();
  });
});
