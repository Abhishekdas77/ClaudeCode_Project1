import type { EngineTopology } from "../../api/responses";
import { formatMs } from "../../store/chatReducer";
import { useWorkflowStore } from "../../store/useWorkflowStore";
import { summaryEntries } from "../../workflow/format";
import { nodeVisual, totalMs, type Execution } from "../../workflow/runState";

const ICON = { idle: "○", running: "●", done: "✓", skipped: "–", error: "✕" } as const;
const TONE = { idle: "text-neutral-400", running: "text-accent-600 animate-pulse", done: "text-emerald-600", skipped: "text-neutral-400", error: "text-red-600" } as const;

function Entries({ title, data }: { title: string; data?: Record<string, unknown> }) {
  const rows = summaryEntries(data);
  return (
    <div className="min-w-0">
      <h5 className="text-[11px] font-semibold uppercase tracking-wide text-neutral-500">{title}</h5>
      {rows.length === 0 ? <p className="mt-1 text-xs text-neutral-400">nothing recorded</p> : (
        <dl className="mt-1 space-y-1 text-xs">
          {rows.map(([k, v]) => (
            <div key={k} className="grid grid-cols-[7.5rem_1fr] gap-2"><dt className="truncate font-mono text-neutral-500" title={k}>{k}</dt><dd className="break-all text-neutral-800">{v}</dd></div>
          ))}
        </dl>
      )}
    </div>
  );
}

function Run({ i, run }: { i: number; run: Execution }) {
  return (
    <li className="rounded-md border border-neutral-200 bg-neutral-50 p-3">
      <p className="text-xs font-medium text-neutral-700">
        Run {i + 1} · {run.status === "running" ? "running…" : run.status}{run.duration_ms != null && <> · <span className="tabular-nums">{formatMs(run.duration_ms)}</span></>}
      </p>
      {run.error && <p role="alert" className="mt-1 text-xs text-red-700">{run.error}</p>}
      <div className="mt-2 grid gap-4 md:grid-cols-2"><Entries title="Input" data={run.input} /><Entries title="Output" data={run.output} /></div>
    </li>
  );
}

/** Per-node execution log (one accordion row per node): status, duration and the I/O of every run, including repeated hops. */
export function NodeTrace({ topology }: { topology: EngineTopology }) {
  const { trace, expanded, toggles, toggleExpanded } = useWorkflowStore();
  return (
    <section aria-label="Execution trace" className="rounded-lg border border-neutral-200 bg-white shadow-sm">
      <h3 className="border-b border-neutral-200 px-4 py-2.5 text-sm font-semibold text-neutral-900">Execution trace</h3>
      <ul className="divide-y divide-neutral-100">
        {topology.nodes.map((n) => {
          const runs = trace.nodeRuns[n.id];
          const v = nodeVisual(runs), open = !!expanded[n.id], on = toggles.nodes[n.id] ?? true;
          return (
            <li key={n.id} id={`trace-${n.id}`}>
              <button type="button" aria-expanded={open} onClick={() => toggleExpanded(n.id)} className="flex w-full items-center gap-3 px-4 py-2 text-left hover:bg-neutral-50">
                <span aria-hidden className={`w-4 text-center ${TONE[v]}`}>{ICON[v]}</span>
                <span className={"flex-1 text-sm " + (on ? "text-neutral-900" : "text-neutral-500")}>{n.label}{!on && <span className="ml-2 rounded bg-neutral-100 px-1.5 text-xs text-neutral-500">off</span>}</span>
                {runs && runs.length > 1 && <span className="rounded-full bg-accent-50 px-1.5 text-xs font-semibold text-accent-700">×{runs.length}</span>}
                <span className="w-20 text-right text-xs tabular-nums text-neutral-500">{runs ? formatMs(totalMs(runs)) : "—"}</span>
                <span aria-hidden className="text-neutral-400">{open ? "▴" : "▾"}</span>
              </button>
              {open && (
                <div className="px-4 pb-3">
                  {runs?.length ? <ol className="space-y-2">{runs.map((r, i) => <Run key={i} i={i} run={r} />)}</ol>
                    : <p className="text-xs text-neutral-500">{on ? "This node has not run yet. Run the pipeline to see its input and output." : "This node is switched off: it is skipped and passes its input through."}</p>}
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
