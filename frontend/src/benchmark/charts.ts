import type { Evaluation, MetricStat } from "./evaluation";
import { ENGINE_LABEL } from "./evaluation";
import { QUESTION_TYPES, type EngineId } from "./types";

/** Engine identity colours: categorical slots 1-3 of the validated palette (light surface). Aqua is < 3:1 on white, so every chart also carries value labels and a table. */
export const ENGINE_COLOR: Record<EngineId, string> = { standard: "#2a78d6", hyde: "#eb6834", graph: "#1baf7a" };
/** A second, non-colour cue per engine (marker shape), for colour-blind readers and greyscale prints. */
export const ENGINE_MARK: Record<EngineId, "circle" | "square" | "diamond"> = { standard: "circle", hyde: "square", graph: "diamond" };

// ------------------------------------------------------------------ grouped bars
export interface BarPanel {
  id: "recall" | "faithfulness" | "er" | "latency";
  title: string;
  kind: "ratio" | "ms";
  direction: "higher" | "lower";
  bars: { engine: EngineId; stat: MetricStat | null; note?: string }[];
  winners: EngineId[];
  /** the whole panel has no measurement (offline faithfulness, ER without a graph engine...) */
  unavailable?: string;
}
/** One panel per KPI: they have different units, so they are small multiples on their own scales, never dual axes. */
export function barPanels(ev: Evaluation): BarPanel[] {
  const E = ev.engines, offline = ev.mode === "offline";
  const winners = (stats: Partial<Record<EngineId, MetricStat>>, dir: "higher" | "lower"): EngineId[] => {
    const have = (Object.entries(stats) as [EngineId, MetricStat][]).filter(([, s]) => s.mean !== null);
    if (have.length < 2) return [];
    const best = have.reduce((a, [, s]) => (dir === "higher" ? Math.max(a, s.mean!) : Math.min(a, s.mean!)), dir === "higher" ? -Infinity : Infinity);
    return have.filter(([, s]) => Math.abs(s.mean! - best) < 1e-9).map(([e]) => e);
  };
  const of = (f: (e: EngineId) => MetricStat) => Object.fromEntries(E.map((e) => [e, f(e)])) as Partial<Record<EngineId, MetricStat>>;
  const erHas = E.filter((e) => ev.perEngine[e].erLinkF1.n > 0);
  return [
    { id: "recall", title: "Retrieval context recall", kind: "ratio", direction: "higher", bars: E.map((e) => ({ engine: e, stat: ev.perEngine[e].recall })), winners: winners(of((e) => ev.perEngine[e].recall), "higher") },
    { id: "faithfulness", title: "Faithfulness", kind: "ratio", direction: "higher", bars: E.map((e) => ({ engine: e, stat: offline ? null : ev.perEngine[e].faithfulness, note: offline ? "offline proxy" : undefined })),
      winners: offline ? [] : winners(of((e) => ev.perEngine[e].faithfulness), "higher"), unavailable: offline ? "Not measured: offline proxy judge" : undefined },
    { id: "er", title: "Entity-relation accuracy (linking F1)", kind: "ratio", direction: "higher", bars: E.map((e) => ({ engine: e, stat: ev.perEngine[e].erLinkF1.n ? ev.perEngine[e].erLinkF1 : null, note: ev.perEngine[e].erLinkF1.n ? undefined : "graph only" })),
      winners: [], unavailable: erHas.length === 0 ? "No entity-relation measurement in this run" : undefined },
    { id: "latency", title: "Latency (mean per question)", kind: "ms", direction: "lower", bars: E.map((e) => ({ engine: e, stat: ev.perEngine[e].latency.total })), winners: winners(of((e) => ev.perEngine[e].latency.total), "lower") },
  ];
}

// ------------------------------------------------------------------------ radar
const RADAR_LABEL: Record<(typeof QUESTION_TYPES)[number], string> = { simple_keyword: "Keyword recall", multi_hop: "Multi-hop recall", vocab_mismatch: "Vocabulary recall" };
export interface RadarModel {
  axes: { id: string; label: string }[];
  series: { engine: EngineId; values: number[] }[];
  /** what was left out and why */
  notes: string[];
}
/**
 * Axes: recall per question type, faithfulness (real judge only) and speed (the fastest engine's mean latency divided by this
 * engine's, so 100% = fastest). An axis any engine has no value for is dropped for everyone, and said so.
 */
export function radarModel(ev: Evaluation): RadarModel {
  const E = ev.engines, notes: string[] = [];
  const cand: { id: string; label: string; value: (e: EngineId) => number | null }[] = QUESTION_TYPES.map((t) => ({ id: t, label: RADAR_LABEL[t], value: (e: EngineId) => ev.perEngine[e].byType[t].recall.mean }));
  if (ev.mode === "llm") cand.push({ id: "faithfulness", label: "Faithfulness", value: (e) => ev.perEngine[e].faithfulness.mean });
  else notes.push("Faithfulness left out: offline proxy judge.");
  const lat = Object.fromEntries(E.map((e) => [e, ev.perEngine[e].latency.total.mean])) as Record<EngineId, number | null>;
  const fastest = Math.min(...E.map((e) => lat[e] ?? Infinity));
  cand.push({ id: "speed", label: "Speed", value: (e) => (lat[e] ? fastest / lat[e]! : null) });
  const axes = cand.filter((a) => {
    const ok = E.every((e) => a.value(e) !== null);
    if (!ok) notes.push(`${a.label} left out: not measured for every engine.`);
    return ok;
  });
  return { axes: axes.map(({ id, label }) => ({ id, label })), series: E.map((engine) => ({ engine, values: axes.map((a) => a.value(engine)!) })), notes };
}

/** Axis k of n starts at the top and runs clockwise. */
export function polar(cx: number, cy: number, r: number, k: number, n: number): { x: number; y: number } {
  const a = (2 * Math.PI * k) / n - Math.PI / 2;
  return { x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) };
}
export const polygonPoints = (values: readonly number[], cx: number, cy: number, R: number): string =>
  values.map((v, k) => { const p = polar(cx, cy, R * Math.min(1, Math.max(0, v)), k, values.length); return `${p.x.toFixed(1)},${p.y.toFixed(1)}`; }).join(" ");

export const labelOf = (e: EngineId) => ENGINE_LABEL[e];


// ------------------------------------------------------------------ latency axis (linear or log)
/** Latencies spanning more than ~30x make a linear axis useless (the fast engines collapse to a sliver). */
export const suggestLogScale = (values: readonly number[]): boolean => {
  const v = values.filter((x) => x > 0);
  return v.length >= 2 && Math.max(...v) / Math.min(...v) > 30;
};
/** Decade ticks (1 ms, 10 ms, 100 ms, ...) covering [1, max]. */
export const logTicks = (max: number): number[] => {
  const top = Math.max(1, Math.ceil(Math.log10(Math.max(max, 1))));
  return Array.from({ length: top + 1 }, (_, i) => 10 ** i);
};
/** Position 0..1 of `v` on a log axis from 1 to `top` (values below 1 ms sit on the baseline). */
export const logPos = (v: number, top: number): number => Math.min(1, Math.max(0, Math.log10(Math.max(v, 1)) / Math.log10(top)));
