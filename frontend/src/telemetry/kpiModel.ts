import type { EngineKpis, KpisResponse } from "../api/responses";
import type { Engine } from "../api/client";
import { formatMs } from "../store/chatReducer";

export type TileState = "value" | "nodata" | "na";
export interface TileModel {
  id: "recall" | "faithfulness" | "er" | "latency";
  title: string;
  state: TileState;
  /** the headline number, formatted (only when state === "value") */
  value?: string;
  /** one line under the value: n, spread, what it is */
  sub?: string;
  /** where the number comes from, always shown */
  source?: string;
  /** why there is no number (state nodata / na) */
  reason?: string;
  badge?: { text: string; title: string };
  series: (number | null)[];
  seriesLabel: string;
  /** unit of the series values, for the sparkline's text alternative */
  seriesUnit: "ratio" | "ms";
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const NO_BENCH = "Run a benchmark in the Benchmark tab: recall, faithfulness and entity-relation accuracy need gold questions.";

/** The four KPI tiles for one engine, from /kpis. A missing measurement is `nodata`, never a number. */
export function buildTiles(k: KpisResponse | null, engine: Engine): TileModel[] {
  const e: EngineKpis | undefined = k?.engines[engine];
  const run = k?.benchmark_run ?? null;
  const offline = run?.llm_mode === "offline";
  const src = run ? `benchmark ${run.run_id} · ${run.n_questions} questions${offline ? " · offline run" : ""}` : undefined;
  const bseries = (key: "recall" | "faithfulness" | "er_link_f1") => e?.series.benchmark?.[key].map((p) => p.value) ?? [];

  const quality = (id: "recall" | "faithfulness", title: string): TileModel => {
    const m = e?.benchmark?.[id] ?? null;
    const base = { id, title, series: bseries(id), seriesLabel: "per question, latest benchmark", seriesUnit: "ratio" as const };
    if (!m) return { ...base, state: "nodata", reason: NO_BENCH };
    return {
      ...base, state: "value", value: pct(m.mean), sub: `mean of ${m.n} question${m.n === 1 ? "" : "s"}`, source: src,
      badge: id === "faithfulness" && offline ? { text: "offline proxy judge", title: "This benchmark ran without an LLM: faithfulness came from a lexical proxy and is not LLM quality." } : undefined,
    };
  };

  const er = ((): TileModel => {
    const base = { id: "er" as const, title: "Entity-relation accuracy", series: bseries("er_link_f1"), seriesLabel: "entity-linking F1 per question, latest benchmark", seriesUnit: "ratio" as const };
    if (engine !== "graph") return { ...base, state: "na", reason: "Graph engine only: the other engines build and use no knowledge graph.", series: [] };
    const b = run?.graph_build_er;
    if (!b || b.triple_recall === null) return { ...base, state: "nodata", reason: NO_BENCH };
    return {
      ...base, state: "value", value: pct(b.triple_recall),
      sub: `${b.correct_triples}/${b.gold_triples} gold relations resolved · entities ${b.entity_resolution_accuracy === null ? "n/a" : pct(b.entity_resolution_accuracy)} (${b.links_correct}/${b.links_total})`,
      source: src,
    };
  })();

  const lat = ((): TileModel => {
    const base = { id: "latency" as const, title: "Latency", seriesLabel: "total per chat query", seriesUnit: "ms" as const, series: e?.series.latency.map((p) => p.total_ms) ?? [] };
    const t = e?.latency?.total;
    if (!t) return { ...base, state: "nodata", reason: "Ask a question in the chat tab. Comparison and benchmark runs are not counted here." };
    return {
      ...base, state: "value", value: formatMs(t.mean), sub: `mean of ${t.n} chat quer${t.n === 1 ? "y" : "ies"} · p50 ${formatMs(t.p50)} · p95 ${formatMs(t.p95)}`,
      source: "live chat runs on this server (cold model loads included)",
    };
  })();

  return [quality("recall", "Retrieval context recall"), quality("faithfulness", "Faithfulness"), er, lat];
}

export interface LatencySegment {
  key: "retrieval_ms" | "graph_traversal_ms" | "llm_ms" | "other_ms";
  label: string;
  ms: number;
}
export interface LatencyBar {
  engine: Engine;
  n: number;
  total: number;
  segments: LatencySegment[];
}
const SEGMENTS: [LatencySegment["key"], string][] = [["retrieval_ms", "Retrieval"], ["graph_traversal_ms", "Graph traversal"], ["llm_ms", "LLM inference"], ["other_ms", "Other"]];

/** Mean latency breakdown per engine (only engines with measured chat runs). `other` is the un-attributed remainder. */
export function latencyBars(k: KpisResponse | null): LatencyBar[] {
  return (["standard", "hyde", "graph"] as const).flatMap((engine) => {
    const l = k?.engines[engine]?.latency;
    if (!l?.total) return [];
    return [{ engine, n: l.n, total: l.total.mean, segments: SEGMENTS.map(([key, label]) => ({ key, label, ms: l.buckets[key]?.mean ?? 0 })) }];
  });
}
