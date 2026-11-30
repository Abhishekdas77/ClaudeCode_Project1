import type { EngineTopology, NodeRunEvent } from "../api/responses";

export type ExecStatus = "running" | "ok" | "skipped" | "error";
export interface Execution {
  status: ExecStatus;
  duration_ms?: number;
  input?: Record<string, unknown>;
  output?: Record<string, unknown>;
  error?: string;
  ts?: string;
}
/** What has happened in the current run: executions per node (in order) and how often each edge carried data. */
export interface RunTrace {
  nodeRuns: Record<string, Execution[]>;
  edgeTaken: Record<string, number>;
  /** consumed[edge]: how many finished executions of the edge's source it has already passed on */
  consumed: Record<string, number>;
}
export const emptyTrace = (): RunTrace => ({ nodeRuns: {}, edgeTaken: {}, consumed: {} });

const finished = (xs: Execution[] | undefined) => (xs ?? []).filter((x) => x.status !== "running").length;

/**
 * Fold one node event into the trace.
 * `started` opens a new execution; the closing event (ok / skipped / error) completes the latest open one.
 * An edge counts as taken when its target starts and its source has a finished execution not yet passed on
 * (so the cyclic edges are taken once per extra hop).
 */
export function applyRunEvent(trace: RunTrace, ev: NodeRunEvent, edges: EngineTopology["edges"]): RunTrace {
  const runs = { ...trace.nodeRuns };
  const list = [...(runs[ev.node] ?? [])];
  let { edgeTaken, consumed } = trace;
  if (ev.status === "started") {
    list.push({ status: "running", input: ev.input, ts: ev.ts });
    edgeTaken = { ...edgeTaken };
    consumed = { ...consumed };
    for (const e of edges)
      if (e.target === ev.node && finished(runs[e.source]) > (consumed[e.id] ?? 0)) {
        consumed[e.id] = (consumed[e.id] ?? 0) + 1;
        edgeTaken[e.id] = (edgeTaken[e.id] ?? 0) + 1;
      }
  } else {
    let i = list.length - 1;
    while (i >= 0 && list[i]!.status !== "running") i--;
    const done: Execution = { status: ev.status, duration_ms: ev.duration_ms, input: ev.input, output: ev.output, error: ev.error, ts: ev.ts };
    if (i >= 0) list[i] = { ...list[i]!, ...done };
    else list.push(done); // a closing event without its start (stream joined late)
  }
  runs[ev.node] = list;
  return { nodeRuns: runs, edgeTaken, consumed };
}

export type NodeVisual = "idle" | "running" | "done" | "skipped" | "error";
/** Visual state of a node: what its latest execution did. */
export function nodeVisual(runs: Execution[] | undefined): NodeVisual {
  const last = runs?.at(-1);
  if (!last) return "idle";
  return last.status === "running" ? "running" : last.status === "ok" ? "done" : last.status;
}

export const totalMs = (runs: Execution[] | undefined) => (runs ?? []).reduce((a, r) => a + (r.duration_ms ?? 0), 0);
