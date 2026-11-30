import type { NodeEvent } from "../api/responses";

export interface NodeProgress {
  node: string;
  status: NodeEvent["status"];
  duration_ms?: number;
}

/** Keep one entry per node (first-seen order); a later event for the same node replaces its status. */
export function applyNodeEvent(nodes: NodeProgress[], ev: NodeEvent): NodeProgress[] {
  const entry: NodeProgress = { node: ev.node, status: ev.status, duration_ms: ev.duration_ms };
  const i = nodes.findIndex((n) => n.node === ev.node);
  if (i < 0) return [...nodes, entry];
  // A cycle (graph engine re-runs nodes per hop): a new "started" restarts the node.
  return nodes.map((n, k) => (k === i ? entry : n));
}

const LABELS: Record<string, string> = {
  expand: "Query expansion",
  hyde_expand: "Hypothetical documents",
  vector: "Vector search",
  bm25: "BM25 search",
  graph: "Graph traversal",
  fuse: "RRF fusion",
  rerank: "Rerank",
  evidence_check: "Evidence check",
  expand_hop: "Hop expansion",
  synthesize: "Synthesis",
};
export const nodeLabel = (node: string): string => LABELS[node] ?? node.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());

export interface LatencyBucket {
  key: string;
  label: string;
  ms: number;
}

/** The four measured buckets (never invented: a missing key is simply absent). */
export function latencyBuckets(t: Record<string, number>): { buckets: LatencyBucket[]; total: number | null } {
  const defs: [string, string][] = [
    ["retrieval_ms", "Retrieval"],
    ["graph_traversal_ms", "Graph traversal"],
    ["llm_ms", "LLM"],
    ["other_ms", "Other"],
  ];
  return {
    buckets: defs.filter(([k]) => typeof t[k] === "number").map(([key, label]) => ({ key, label, ms: t[key]! })),
    total: typeof t.total_ms === "number" ? t.total_ms : null,
  };
}

export function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`;
}
