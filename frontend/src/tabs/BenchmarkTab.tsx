import { useEffect, useMemo } from "react";
import { buildEvaluation } from "../benchmark/evaluation";
import { DrillDown } from "../components/benchmark/DrillDown";
import { EvaluationMatrix, ReferencePanel } from "../components/benchmark/EvaluationMatrix";
import { ExportBar } from "../components/benchmark/ExportBar";
import { KpiBars, LatencyBoxPlot, RadarChart } from "../components/benchmark/Charts";
import { PrintAppendix, PrintHeader } from "../components/benchmark/PrintReport";
import { RunPanel } from "../components/benchmark/RunPanel";
import { VerdictCard } from "../components/benchmark/VerdictCard";
import { SourcePanel } from "../components/SourcePanel";
import { useBenchmarkStore } from "../store/useBenchmarkStore";

/** Tab 5: run the benchmark live, compare Standard vs HyDE vs Graph RAG, drill into every question, export. */
export function BenchmarkTab() {
  const { runs, reference, selected, loadRuns, loadReference, loadGold, selectRun } = useBenchmarkStore();
  useEffect(() => { void loadReference(); void loadGold(); void loadRuns(); }, [loadReference, loadGold, loadRuns]);
  // open the newest saved run when the tab opens (once)
  const newest = runs.state === "ok" ? runs.data[0]?.run_id : undefined;
  useEffect(() => { if (newest && selected.runId === null) void selectRun(newest); }, [newest, selected.runId, selectRun]);

  const run = selected.state === "ok" ? selected.run! : null;
  const ev = useMemo(() => (run ? buildEvaluation(run, reference.data ?? null) : null), [run, reference.data]);

  return (
    <div className="space-y-4">
      <div className="space-y-4 print:hidden"><RunPanel /></div>
      <div className="space-y-4">
        {runs.state === "error" && <p role="alert" className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800 print:hidden">Could not load the saved runs: {runs.error.message} {runs.error.hint}</p>}
        {runs.state === "ok" && runs.data.length === 0 && selected.state === "idle" && (
          <div className="rounded-lg border border-dashed border-neutral-300 bg-white p-10 text-center print:hidden"><p className="text-lg font-semibold text-neutral-500">No benchmark results yet</p><p className="mt-1 text-sm text-neutral-500">Run the live benchmark above: the matrix, charts and drill-down appear here, computed from the run.</p></div>
        )}
        {selected.state === "loading" && <div role="status" aria-label="Loading the run" className="h-64 animate-pulse rounded-lg bg-neutral-200 print:hidden" />}
        {selected.state === "error" && selected.error && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-5 text-red-800 print:hidden"><p className="font-medium">Could not open run {selected.runId}</p><p className="mt-1 text-sm">{selected.error.message}</p>{selected.error.hint && <p className="text-sm text-red-700">{selected.error.hint}</p>}
            <button type="button" onClick={() => selected.runId && void selectRun(selected.runId)} className="mt-3 rounded bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-700">Retry</button></div>
        )}
        {reference.state === "error" && <p role="note" className="text-xs text-neutral-500 print:hidden">The reference expectations could not be loaded; measured values are shown without them.</p>}
        {run && ev && (
          <>
            <PrintHeader run={run} ev={ev} />
            <div className="flex flex-wrap items-center justify-between gap-3 print:hidden"><h2 className="text-lg font-semibold text-neutral-900">Results: <span className="font-mono text-base">{run.run_id}</span></h2><ExportBar run={run} ev={ev} /></div>
            <VerdictCard ev={ev} />
            <EvaluationMatrix ev={ev} />
            <ReferencePanel ev={ev} />
            <KpiBars ev={ev} />
            <div className="grid gap-4 xl:grid-cols-2 print:grid-cols-1"><RadarChart ev={ev} /><LatencyBoxPlot ev={ev} /></div>
            <div className="print:hidden"><DrillDown run={run} /></div>
            <PrintAppendix run={run} ev={ev} />
          </>
        )}
        <div className="print:hidden"><SourcePanel /></div>
      </div>
    </div>
  );
}
