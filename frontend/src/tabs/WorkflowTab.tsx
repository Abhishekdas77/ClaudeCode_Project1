import { useEffect } from "react";
import { ComparePanel } from "../components/flow/ComparePanel";
import { NodeTrace } from "../components/flow/NodeTrace";
import { RunPanel } from "../components/flow/RunPanel";
import { WorkflowCanvas } from "../components/flow/WorkflowCanvas";
import { SourcePanel } from "../components/SourcePanel";
import { ENGINES, useAppStore } from "../store/useAppStore";
import { useWorkflowStore } from "../store/useWorkflowStore";

const LEGEND: [string, string][] = [["border-neutral-300 bg-white", "idle"], ["border-accent-600 bg-white", "running"], ["border-emerald-500 bg-white", "done"], ["border-neutral-400 bg-white", "skipped"], ["border-dashed border-neutral-400 bg-neutral-100", "switched off"]];

/** Tab 3: the engine's LangGraph DAG with per-node/edge switches, live execution and a toggle-ablation comparison. */
export function WorkflowTab() {
  const engine = useAppStore((s) => s.engine);
  const { load, toggles, toggleError, loadWorkflow, resetToggles } = useWorkflowStore();
  useEffect(() => { void loadWorkflow(); }, [loadWorkflow]);
  const topology = load.state === "ok" ? load.engines[engine] : undefined;
  const off = Object.values(toggles.nodes).filter((v) => !v).length + Object.values(toggles.edges).filter((v) => !v).length;
  const label = ENGINES.find((e) => e.value === engine)?.label;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-neutral-200 bg-white px-4 py-2.5 shadow-sm">
        <p className="text-sm text-neutral-700"><strong className="text-neutral-900">{label} engine.</strong> Switch nodes and relations on or off, then run a query to watch it execute. Change the engine in the top bar.</p>
        <div className="flex items-center gap-3">
          <ul className="hidden items-center gap-3 text-xs text-neutral-600 xl:flex" aria-label="Legend">{LEGEND.map(([cls, t]) => <li key={t} className="flex items-center gap-1.5"><span aria-hidden className={`h-3 w-4 rounded-sm border-2 ${cls}`} />{t}</li>)}</ul>
          <button type="button" onClick={resetToggles} disabled={off === 0} className="rounded-md border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-800 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40">
            Turn everything on{off > 0 ? ` (${off} off)` : ""}
          </button>
        </div>
      </div>

      {toggleError && (
        <p role="alert" className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800"><strong>{toggleError.message}.</strong> {toggleError.hint}</p>
      )}

      {(load.state === "idle" || load.state === "loading") && (
        <div role="status" className="flex h-[34rem] items-center justify-center rounded-lg border border-neutral-200 bg-white text-sm text-neutral-500"><span aria-hidden className="mr-3 h-5 w-5 animate-spin rounded-full border-2 border-neutral-300 border-t-accent-600" />Loading the workflow…</div>
      )}
      {load.state === "error" && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-6 text-center text-red-800">
          <p className="font-medium">Could not load the workflow</p><p className="mt-1 text-sm">{load.error.message}</p>{load.error.hint && <p className="text-sm text-red-700">{load.error.hint}</p>}
          <button type="button" onClick={() => void loadWorkflow()} className="mt-3 rounded bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-700">Retry</button>
        </div>
      )}
      {load.state === "ok" && !topology && <p role="alert" className="rounded-lg border border-neutral-200 bg-white p-6 text-center text-sm text-neutral-600">The server has no workflow definition for the “{engine}” engine.</p>}

      {topology && (
        <>
          <RunPanel />
          <WorkflowCanvas topology={topology} />
          <ComparePanel />
          <NodeTrace topology={topology} />
        </>
      )}
      <SourcePanel />
    </div>
  );
}
