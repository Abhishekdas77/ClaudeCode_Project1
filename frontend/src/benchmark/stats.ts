/** Small statistics helpers (all pure; `null`/empty input never produces a made-up number). */

export function mean(xs: readonly number[]): number | null {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
}
/** Sample standard deviation (n-1); null below 2 values. */
export function sd(xs: readonly number[]): number | null {
  if (xs.length < 2) return null;
  const m = mean(xs)!;
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}
/** Linear-interpolation quantile (same as numpy's default, which the backend uses for p50/p95). */
export function quantile(sorted: readonly number[], q: number): number | null {
  if (!sorted.length) return null;
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}
// two-sided 95% t critical values for df = 1..30
const T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145, 2.131, 2.12, 2.11, 2.101, 2.093, 2.086, 2.08, 2.074, 2.069, 2.064, 2.06, 2.056, 2.052, 2.048, 2.045, 2.042];
/** 95% confidence interval of the mean (t distribution); null for fewer than 2 values. */
export function ci95(xs: readonly number[]): [number, number] | null {
  const s = sd(xs);
  if (s === null) return null;
  const t = xs.length - 1 <= 30 ? T95[xs.length - 2]! : 1.96;
  const half = (t * s) / Math.sqrt(xs.length), m = mean(xs)!;
  return [m - half, m + half];
}

export interface BoxStats {
  n: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  /** whiskers reach the most extreme values within 1.5 IQR of the box */
  lowWhisker: number;
  highWhisker: number;
  outliers: number[];
}
export function boxStats(values: readonly number[]): BoxStats | null {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  const q1 = quantile(s, 0.25)!, median = quantile(s, 0.5)!, q3 = quantile(s, 0.75)!;
  const iqr = q3 - q1, lo = q1 - 1.5 * iqr, hi = q3 + 1.5 * iqr;
  const inside = s.filter((v) => v >= lo && v <= hi);
  return { n: s.length, min: s[0]!, q1, median, q3, max: s.at(-1)!, lowWhisker: inside[0]!, highWhisker: inside.at(-1)!, outliers: s.filter((v) => v < lo || v > hi) };
}

/** Round "nice" tick values covering [0, max] for a chart axis. */
export function niceTicks(max: number, target = 5): number[] {
  if (!(max > 0)) return [0, 1];
  const raw = max / target, pow = 10 ** Math.floor(Math.log10(raw)), f = raw / pow;
  const step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * pow;
  const out: number[] = [];
  for (let v = 0; v <= max + step * 0.999; v += step) out.push(+v.toFixed(10));
  return out;
}
