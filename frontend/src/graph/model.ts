import type { GraphLinkData, GraphNodeData } from "../api/responses";

/** Index arrays for fast per-frame / per-click work (no object graph traversal). */
export interface GraphIndex {
  nodes: readonly GraphNodeData[];
  links: readonly GraphLinkData[];
  nodeIdx: Map<string, number>;
  linkIdx: Map<string, number>;
  /** link endpoints as node indexes (-1 if an endpoint is missing from the export) */
  src: Int32Array;
  dst: Int32Array;
  /** undirected adjacency: neighbours[i] = node indexes */
  neighbours: number[][];
}

export function buildIndex(nodes: readonly GraphNodeData[], links: readonly GraphLinkData[]): GraphIndex {
  const nodeIdx = new Map(nodes.map((n, i) => [n.id, i]));
  const linkIdx = new Map(links.map((l, i) => [l.id, i]));
  const src = new Int32Array(links.length);
  const dst = new Int32Array(links.length);
  const neighbours: number[][] = nodes.map(() => []);
  links.forEach((l, i) => {
    const a = nodeIdx.get(l.source) ?? -1, b = nodeIdx.get(l.target) ?? -1;
    src[i] = a;
    dst[i] = b;
    if (a >= 0 && b >= 0) {
      neighbours[a]!.push(b);
      neighbours[b]!.push(a);
    }
  });
  return { nodes, links, nodeIdx, linkIdx, src, dst, neighbours };
}

export interface ActiveState {
  nodeActive: Uint8Array;
  edgeActive: Uint8Array;
  nodeSelected: Uint8Array;
  edgeSelected: Uint8Array;
  activeNodes: number;
  activeEdges: number;
  /** false: nothing selected, so nothing is restricted and every node/edge is active */
  restricting: boolean;
  /** selected ids that are not part of the loaded view (hidden by the practice-area filter or the node limit) */
  hiddenSelected: { nodes: number; edges: number };
}

/**
 * Which nodes/edges are ACTIVE, with exactly the backend's semantics (`GraphFilter(node_ids or None, edge_ids or None)`):
 * - no selected nodes: every node is active; otherwise only the selected ones
 * - an edge is active when both endpoints are active AND (no selected edges, or it is one of them)
 * Selecting an edge therefore narrows retrieval to exactly the selected edges.
 */
export function computeActive(ix: GraphIndex, selNodes: ReadonlySet<string>, selEdges: ReadonlySet<string>): ActiveState {
  const nN = ix.nodes.length, nE = ix.links.length;
  const nodeActive = new Uint8Array(nN), edgeActive = new Uint8Array(nE);
  const nodeSelected = new Uint8Array(nN), edgeSelected = new Uint8Array(nE);
  let seenN = 0, seenE = 0;
  ix.nodes.forEach((n, i) => {
    if (selNodes.has(n.id)) (nodeSelected[i] = 1), seenN++;
    nodeActive[i] = selNodes.size === 0 || nodeSelected[i] ? 1 : 0;
  });
  let activeNodes = 0, activeEdges = 0;
  for (let i = 0; i < nN; i++) activeNodes += nodeActive[i]!;
  ix.links.forEach((l, j) => {
    if (selEdges.has(l.id)) (edgeSelected[j] = 1), seenE++;
    const a = ix.src[j]!, b = ix.dst[j]!;
    edgeActive[j] = a >= 0 && b >= 0 && nodeActive[a] && nodeActive[b] && (selEdges.size === 0 || edgeSelected[j]) ? 1 : 0;
    activeEdges += edgeActive[j]!;
  });
  return {
    nodeActive, edgeActive, nodeSelected, edgeSelected, activeNodes, activeEdges,
    restricting: selNodes.size > 0 || selEdges.size > 0,
    hiddenSelected: { nodes: selNodes.size - seenN, edges: selEdges.size - seenE },
  };
}

/** Node ids within `k` undirected hops of the seeds (seeds included). Unknown seeds are ignored. */
export function neighbourhood(ix: GraphIndex, seeds: Iterable<string>, k: number): Set<string> {
  const dist = new Map<number, number>();
  let frontier: number[] = [];
  for (const id of seeds) {
    const i = ix.nodeIdx.get(id);
    if (i !== undefined && !dist.has(i)) (dist.set(i, 0), frontier.push(i));
  }
  for (let hop = 1; hop <= k && frontier.length; hop++) {
    const next: number[] = [];
    for (const i of frontier)
      for (const j of ix.neighbours[i]!)
        if (!dist.has(j)) (dist.set(j, hop), next.push(j));
    frontier = next;
  }
  return new Set([...dist.keys()].map((i) => ix.nodes[i]!.id));
}

const fold = (s: string) => s.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "").replace(/\s+/g, " ").trim();

/** Search by label or alias: exact match, then prefix, then substring; ties by degree. */
export function searchNodes(nodes: readonly GraphNodeData[], query: string, limit = 50): number[] {
  const q = fold(query);
  if (!q) return [];
  const scored: [number, number][] = [];
  nodes.forEach((n, i) => {
    let best = 0;
    for (const form of [n.label, ...n.aliases]) {
      const f = fold(form);
      const s = f === q ? 3 : f.startsWith(q) ? 2 : f.includes(q) ? 1 : 0;
      if (s > best) best = s;
    }
    if (best) scored.push([i, best]);
  });
  scored.sort((a, b) => b[1] - a[1] || nodes[b[0]]!.degree - nodes[a[0]]!.degree || a[0] - b[0]);
  return scored.slice(0, limit).map(([i]) => i);
}

export function toggled<T>(set: ReadonlySet<T>, v: T): Set<T> {
  const next = new Set(set);
  if (!next.delete(v)) next.add(v);
  return next;
}
