import { useEffect, useMemo } from "react";
import type { Engine } from "../api/client";
import { HyperparamCard } from "../components/telemetry/HyperparamCard";
import { KpiTile } from "../components/telemetry/KpiTile";
import { LatencyBreakdown } from "../components/telemetry/LatencyBreakdown";
import { ReindexPanel } from "../components/telemetry/ReindexPanel";
import { ENGINES, useAppStore } from "../store/useAppStore";
import { useTelemetryStore } from "../store/useTelemetryStore";
import { buildTiles, latencyBars } from "../telemetry/kpiModel";

const REFRESH_MS = 10_000;
const TREND_CHOICES = [10, 30, 100];

/** Tab 4: tune the retrieval hyperparameters and watch the measured KPIs (never placeholders). */
export function TelemetryTab() {
  const { engine, setEngine } = useAppStore();
  const { hp, kpis, kpisAt, kpisRefreshError, n, setN, loadHyperparams, loadKpis } = useTelemetryStore();
  useEffect(() => {
    void loadHyperparams();
    void loadKpis();
    // live: refresh while the tab is open and visible
    const t = setInterval(() => { if (!document.hidden) void loadKpis(); }, REFRESH_MS);
    return () => clearInterval(t);
  }, [loadHyperparams, loadKpis]);

  const kpiData = kpis.state === "ok" ? kpis.data : null;
  const tiles = useMemo(() => buildTiles(kpiData, engine), [kpiData, engine]);
  const bars = useMemo(() => latencyBars(kpiData), [kpiData]);

  return (
    <div className="space-y-8">
      <section aria-label="Hyperparameters" className="space-y-4">
        <header><h2 className="text-lg font-semibold text-neutral-900">Hyperparameters</h2><p className="text-sm text-neutral-600">Each card is applied on its own. Only chunking needs the documents to be re-indexed.</p></header>
        {(hp.state === "idle" || hp.state === "loading") && <div role="status" aria-label="Loading hyperparameters" className="grid animate-pulse gap-4 md:grid-cols-2">{[1, 2, 3, 4].map((i) => <div key={i} className="h-56 rounded-lg bg-neutral-200" />)}</div>}
        {hp.state === "error" && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-5 text-red-800"><p className="font-medium">Could not load the hyperparameters</p><p className="mt-1 text-sm">{hp.error.message}</p>{hp.error.hint && <p className="text-sm text-red-700">{hp.error.hint}</p>}
            <button type="button" onClick={() => void loadHyperparams()} className="mt-3 rounded bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-700">Retry</button></div>
        )}
        {hp.state === "ok" && (
          <>
            <ReindexPanel hp={hp.data} />
            <div className="grid gap-4 md:grid-cols-2">
              <HyperparamCard id="chunking" title="Chunking" hp={hp.data} effect="Existing documents keep their old chunks until you re-index."
                summary="How documents are split before embedding. Legal clauses are never split inside a chunk, so a chunk can exceed the size when a single clause is longer."
                fields={[{ key: "chunk_size", label: "Chunk size", unit: "tokens", help: "bge-large reads 512 tokens" }, { key: "chunk_overlap", label: "Overlap", unit: "tokens", help: "below the chunk size" }]}>
                {hp.data.chunk_size > 510 && <p className="mt-3 rounded bg-neutral-50 p-2 text-xs text-neutral-600">Chunks above 510 tokens are embedded in overlapping windows and averaged (the model reads at most 512).</p>}
              </HyperparamCard>
              <HyperparamCard id="hyde" title="Multi-HyDE" hp={hp.data} effect="Applies from the next question."
                summary="How many hypothetical answers the HyDE engine writes (from different angles) and searches with. More passages widen the search but add one LLM call each."
                fields={[{ key: "hyde_n", label: "Hypothetical passages (N)" }]} />
              <HyperparamCard id="hops" title="Graph hop radius" hp={hp.data} effect="Applies from the next question."
                summary="How many relations away from the entities in the question the graph engine looks for evidence. Larger radii find more but dilute precision."
                fields={[{ key: "graph_hops_k", label: "Hops (k)" }]} />
              <HyperparamCard id="rrf" title="RRF constant α" hp={hp.data} effect="Applies from the next question."
                summary="Reciprocal Rank Fusion merges the vector, BM25 and graph rankings with 1 / (α + rank). A small α rewards top ranks strongly; a large α flattens the differences."
                fields={[{ key: "rrf_alpha", label: "α" }]} />
            </div>
          </>
        )}
      </section>

      <section aria-label="KPIs" className="space-y-4">
        <header className="flex flex-wrap items-end justify-between gap-3">
          <div><h2 className="text-lg font-semibold text-neutral-900">KPIs</h2><p className="text-sm text-neutral-600">Measured values only; refreshed every {REFRESH_MS / 1000} s.</p></div>
          <div className="flex flex-wrap items-center gap-4">
            <div role="radiogroup" aria-label="Engine" className="inline-flex rounded-md border border-neutral-300 p-0.5">
              {ENGINES.map((e) => (
                <button key={e.value} type="button" role="radio" aria-checked={e.value === engine} onClick={() => setEngine(e.value as Engine)}
                  className={"rounded px-3 py-1 text-sm font-medium " + (e.value === engine ? "bg-accent-600 text-white" : "text-neutral-700 hover:bg-neutral-100")}>{e.label}</button>
              ))}
            </div>
            <label className="flex items-center gap-2 text-sm text-neutral-600">Trend: last
              <select value={n} onChange={(e) => setN(Number(e.target.value))} className="rounded-md border border-neutral-300 bg-white px-2 py-1 text-sm text-neutral-900">{TREND_CHOICES.map((c) => <option key={c} value={c}>{c}</option>)}</select>
            </label>
            <button type="button" onClick={() => void loadKpis()} className="text-sm font-medium text-neutral-600 underline underline-offset-2 hover:text-neutral-900">Refresh</button>
          </div>
        </header>

        {(kpis.state === "idle" || kpis.state === "loading") && <div role="status" aria-label="Loading KPIs" className="grid animate-pulse gap-4 md:grid-cols-2 xl:grid-cols-4">{[1, 2, 3, 4].map((i) => <div key={i} className="h-44 rounded-lg bg-neutral-200" />)}</div>}
        {kpis.state === "error" && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-5 text-red-800"><p className="font-medium">Could not load the KPIs</p><p className="mt-1 text-sm">{kpis.error.message}</p>{kpis.error.hint && <p className="text-sm text-red-700">{kpis.error.hint}</p>}
            <button type="button" onClick={() => void loadKpis()} className="mt-3 rounded bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-700">Retry</button></div>
        )}
        {kpiData && kpisRefreshError && (
          <p role="alert" className="flex flex-wrap items-center gap-x-3 rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
            <span><strong>Could not refresh the KPIs</strong> ({kpisRefreshError.message}). These numbers are from {kpisAt ? new Date(kpisAt).toLocaleTimeString() : "an earlier load"}.</span>
            <button type="button" onClick={() => void loadKpis()} className="font-medium underline underline-offset-2">Retry</button>
          </p>
        )}
        {kpiData && (
          <>
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">{tiles.map((t) => <KpiTile key={t.id} tile={t} />)}</div>
            <LatencyBreakdown bars={bars} selected={engine} />
          </>
        )}
      </section>
    </div>
  );
}
