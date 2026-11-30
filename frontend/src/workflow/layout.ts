import type { EngineTopology } from "../api/responses";

export const NODE_W = 196;
export const NODE_H = 92;
const COL_GAP = 262;
const ROW_GAP = 128;

export interface FlowPlacement {
  positions: Map<string, { x: number; y: number }>;
  /** handle ids per edge (default: right side of the source -> left side of the target) */
  handles: Map<string, { source: string; target: string }>;
  /** edges that point backwards (the hop cycle) */
  backEdges: Set<string>;
}

/**
 * Left-to-right layout of an engine DAG.
 * - ranks: longest path from the entry over the UNCONDITIONAL edges; targets reachable only through a conditional edge
 *   (the extra-hop node, synthesis) are ranked after them. An edge that does not advance the rank is a BACK edge
 *   (the hop cycle). This does not depend on traversal order, unlike picking back edges with a DFS.
 * - nodes of one rank are stacked and centred; a node whose outgoing edge goes back (the extra-hop node) is
 *   placed directly BELOW its predecessor, and its edges leave/enter through the bottom/top/left handles
 */
export function layoutDag(t: Pick<EngineTopology, "entry" | "nodes" | "edges">): FlowPlacement {
  const edgeById = new Map(t.edges.map((e) => [e.id, e]));
  const rank = new Map<string, number>([[t.entry, 0]]);
  for (let pass = 0; pass < t.nodes.length; pass++)
    for (const e of t.edges) if (!e.conditional && rank.has(e.source)) rank.set(e.target, Math.max(rank.get(e.target) ?? 0, rank.get(e.source)! + 1));
  let grew = true;
  while (grew) {
    grew = false;
    for (const e of t.edges)
      if (e.conditional && rank.has(e.source) && !rank.has(e.target)) (rank.set(e.target, rank.get(e.source)! + 1), (grew = true));
    for (const e of t.edges) // unconditional edges out of the newly ranked nodes may rank further nodes (never re-rank)
      if (!e.conditional && rank.has(e.source) && !rank.has(e.target)) (rank.set(e.target, rank.get(e.source)! + 1), (grew = true));
  }
  const back = new Set(t.edges.filter((e) => (rank.get(e.target) ?? 0) <= (rank.get(e.source) ?? 0)).map((e) => e.id));

  // loop nodes: the source of a back edge hangs below the node that feeds it
  const loopNodes = new Map<string, string>(); // loop node -> its predecessor
  for (const id of back) {
    const loop = edgeById.get(id)!.source;
    const feeder = t.edges.find((e) => e.target === loop && !back.has(e.id));
    if (feeder) loopNodes.set(loop, feeder.source);
  }

  const columns = new Map<number, string[]>();
  for (const n of t.nodes) {
    if (loopNodes.has(n.id)) continue;
    const r = rank.get(n.id) ?? 0;
    columns.set(r, [...(columns.get(r) ?? []), n.id]);
  }
  const positions = new Map<string, { x: number; y: number }>();
  for (const [r, ids] of columns) ids.forEach((id, i) => positions.set(id, { x: r * COL_GAP, y: (i - (ids.length - 1) / 2) * ROW_GAP }));
  for (const [loop, feeder] of loopNodes) {
    const f = positions.get(feeder)!;
    positions.set(loop, { x: f.x, y: f.y + ROW_GAP * 1.9 });
  }

  const handles = new Map<string, { source: string; target: string }>();
  for (const e of t.edges) {
    if (back.has(e.id)) handles.set(e.id, { source: "l-out", target: "b-in" });
    else if (loopNodes.get(e.target) === e.source) handles.set(e.id, { source: "b-out", target: "t-in" });
    else handles.set(e.id, { source: "r-out", target: "l-in" });
  }
  return { positions, handles, backEdges: back };
}
