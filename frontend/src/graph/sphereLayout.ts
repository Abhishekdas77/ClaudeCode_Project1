import type { GraphNodeData } from "../api/responses";
import { typeRank } from "./palette";

export type GroupBy = "type" | "community";
export const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

/** i-th of n points on the unit sphere (Fibonacci lattice: near-uniform, ordered north to south). */
export function fibonacciPoint(i: number, n: number): [number, number, number] {
  const y = 1 - (2 * (i + 0.5)) / n;
  const r = Math.sqrt(Math.max(0, 1 - y * y));
  const t = i * GOLDEN_ANGLE;
  return [r * Math.cos(t), y, r * Math.sin(t)];
}

/** Radius that keeps roughly `spacing` world units between neighbouring nodes. */
export const sphereRadius = (n: number): number => Math.max(70, 4.6 * Math.sqrt(n));
/** Typical distance between neighbours on the sphere. */
export const nodeSpacing = (n: number, radius: number): number => Math.sqrt((4 * Math.PI * radius * radius) / Math.max(n, 1));

export interface SphereLayout {
  /** x,y,z per node, in the SAME order as the input nodes. */
  positions: Float32Array;
  radius: number;
  spacing: number;
  /** Group key per band in north-to-south order (entity types or community ids). */
  groups: { key: string; count: number }[];
}

/**
 * Fixed positions on a sphere. Nodes are sequenced group by group (type bands in palette order, or communities)
 * and assigned consecutive Fibonacci points, so each group occupies one latitude band; inside a group they are
 * ordered by community then degree, so related nodes sit next to each other along the spiral.
 * Deterministic: the same data always gives the same layout (no physics, nothing moves).
 */
export function layoutSphere(nodes: readonly GraphNodeData[], groupBy: GroupBy): SphereLayout {
  const n = nodes.length;
  const radius = sphereRadius(n);
  const keyOf = (d: GraphNodeData) => (groupBy === "type" ? d.type : String(d.community));
  const order = nodes.map((_, i) => i);
  order.sort((a, b) => {
    const x = nodes[a]!, y = nodes[b]!;
    if (groupBy === "type") {
      const r = typeRank(x.type) - typeRank(y.type);
      if (r) return r;
      if (x.type !== y.type) return x.type < y.type ? -1 : 1; // different unknown types: stable by name
    } else if (x.community !== y.community) return x.community - y.community;
    return groupBy === "type" && x.community !== y.community ? x.community - y.community : y.degree - x.degree || (x.id < y.id ? -1 : 1);
  });
  const positions = new Float32Array(n * 3);
  const groups: { key: string; count: number }[] = [];
  order.forEach((nodeIdx, seq) => {
    const [x, y, z] = fibonacciPoint(seq, n);
    positions.set([x * radius, y * radius, z * radius], nodeIdx * 3);
    const key = keyOf(nodes[nodeIdx]!);
    if (groups.at(-1)?.key === key) groups.at(-1)!.count++;
    else groups.push({ key, count: 1 });
  });
  return { positions, radius, spacing: nodeSpacing(n, radius), groups };
}

/**
 * Node radius from degree: sqrt scale between 14% and 36% of the neighbour spacing, never larger than `maxRadius`
 * (a sphere of few nodes has a huge spacing; without the cap its nodes would be oversized blobs).
 */
export function nodeRadii(nodes: readonly GraphNodeData[], spacing: number, maxRadius = Infinity): Float32Array {
  const max = Math.max(1, ...nodes.map((d) => d.degree));
  return Float32Array.from(nodes, (d) => Math.min(maxRadius, spacing * (0.14 + 0.22 * Math.sqrt(d.degree / max))));
}
