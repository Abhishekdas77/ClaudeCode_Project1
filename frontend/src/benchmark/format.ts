import { formatMs } from "../store/chatReducer";
import type { MetricStat } from "./evaluation";

export const pct = (v: number | null | undefined, digits = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(digits)}%`);
export const ms = (v: number | null | undefined) => (v === null || v === undefined ? "—" : formatMs(v));
/** "94.0%", "1.20 s" or an en dash: never a placeholder number. */
export const fmtStat = (s: MetricStat | null | undefined, kind: "ratio" | "ms"): string => (!s || s.mean === null ? "—" : kind === "ratio" ? pct(s.mean) : ms(s.mean));
/** "± x" half-width of the 95% interval, or empty when it cannot be computed. */
export const fmtCi = (s: MetricStat | null | undefined, kind: "ratio" | "ms"): string => {
  if (!s?.ci || s.mean === null) return "";
  const half = (s.ci[1] - s.ci[0]) / 2;
  return `±${kind === "ratio" ? `${(half * 100).toFixed(0)} pp` : formatMs(half)}`;
};
