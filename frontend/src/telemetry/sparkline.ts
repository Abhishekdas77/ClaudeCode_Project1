export interface SparkGeometry {
  /** one SVG path per run of consecutive values (a missing value breaks the line) */
  paths: string[];
  /** the most recent measured point */
  last: { x: number; y: number } | null;
  /** isolated points (a run of length 1 has no line to draw) */
  dots: { x: number; y: number }[];
  min: number | null;
  max: number | null;
  n: number;
}

/**
 * Geometry of a sparkline for `values` (oldest first; `null` = not measured, leaves a gap).
 * y is scaled to the data's own min..max (flat data sits on the middle line), x is spread evenly over the
 * *positions* so a gap keeps its width.
 */
export function sparkline(values: readonly (number | null)[], width: number, height: number, pad = 3): SparkGeometry {
  const real = values.filter((v): v is number => v !== null && Number.isFinite(v));
  if (!real.length) return { paths: [], last: null, dots: [], min: null, max: null, n: 0 };
  const min = Math.min(...real), max = Math.max(...real);
  const xs = (i: number) => (values.length === 1 ? width / 2 : pad + (i * (width - 2 * pad)) / (values.length - 1));
  const ys = (v: number) => (max === min ? height / 2 : height - pad - ((v - min) / (max - min)) * (height - 2 * pad));
  const runs: { x: number; y: number }[][] = [];
  let cur: { x: number; y: number }[] = [];
  values.forEach((v, i) => {
    if (v === null || !Number.isFinite(v)) {
      if (cur.length) runs.push(cur);
      cur = [];
    } else cur.push({ x: xs(i), y: ys(v) });
  });
  if (cur.length) runs.push(cur);
  const f = (n: number) => n.toFixed(1);
  return {
    paths: runs.filter((r) => r.length > 1).map((r) => r.map((p, i) => `${i ? "L" : "M"}${f(p.x)} ${f(p.y)}`).join(" ")),
    dots: runs.filter((r) => r.length === 1).map((r) => r[0]!),
    last: runs.at(-1)!.at(-1)!,
    min, max, n: real.length,
  };
}
