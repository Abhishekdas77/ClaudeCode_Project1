import { formatMs } from "../store/chatReducer";
import type { MetricRow } from "./diff";

/** Compact one-line rendering of an event I/O summary value ({n, top} chunk lists, arrays, scalars, small objects). */
export function formatSummary(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value.length > 160 ? value.slice(0, 159) + "…" : value || "(empty)";
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) {
    if (!value.length) return "none";
    const shown = value.slice(0, 6).map((v) => (typeof v === "string" ? v : JSON.stringify(v))).join(", ");
    return value.length > 6 ? `${shown} … (+${value.length - 6} more)` : shown;
  }
  const o = value as Record<string, unknown>;
  if (typeof o.n === "number") {
    const top = Array.isArray(o.top) && o.top.length ? ` · top: ${(o.top as string[]).join(", ")}` : "";
    return `${o.n} item${o.n === 1 ? "" : "s"}${top}`;
  }
  const s = JSON.stringify(o);
  return s.length > 160 ? s.slice(0, 159) + "…" : s;
}

export const summaryEntries = (s: Record<string, unknown> | undefined): [string, string][] => Object.entries(s ?? {}).map(([k, v]) => [k, formatSummary(v)]);

const fmtValue = (v: number, unit: MetricRow["unit"]): string => (unit === "ms" ? formatMs(v) : unit === "ratio" ? `${(v * 100).toFixed(1)}%` : String(Math.round(v * 100) / 100));

/** A measured value, or an en dash (never a made-up number). */
export const formatMetric = (v: number | null, unit: MetricRow["unit"]): string => (v === null ? "—" : fmtValue(v, unit));

/** "+120 ms (+34%)", "−5.0 pp", "no change", or "—" when either side was not measured. */
export function formatDelta(r: MetricRow): string {
  if (r.delta === null) return "—";
  if (Math.abs(r.delta) < 1e-9) return "no change";
  const sign = r.delta > 0 ? "+" : "−";
  const abs = Math.abs(r.delta);
  const main = r.unit === "ratio" ? `${(abs * 100).toFixed(1)} pp` : r.unit === "ms" ? formatMs(abs) : String(Math.round(abs * 100) / 100);
  // A baseline near zero makes percentages meaningless (+69042%): from 10x on, say "x700" instead.
  const rel = r.unit === "ratio" || r.pct === null ? "" : r.a && r.b && Math.abs(r.b / r.a) >= 10 ? ` (×${Math.round(r.b / r.a)})` : ` (${sign}${Math.abs(r.pct * 100).toFixed(0)}%)`;
  return `${sign}${main}${rel}`;
}
