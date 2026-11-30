import type { Evaluation } from "../../benchmark/evaluation";
import { ENGINE_LABEL, TYPE_LABEL } from "../../benchmark/evaluation";
import { ms, pct } from "../../benchmark/format";
import type { BenchRun } from "../../benchmark/types";

/** Title block shown only on paper (the on-screen sections below it are printed in place). */
export function PrintHeader({ run, ev }: { run: BenchRun; ev: Evaluation }) {
  const c = run.config;
  return (
    <header className="mb-4 hidden border-b-2 border-accent-600 pb-2 print:block">
      <h1 className="text-xl font-bold text-neutral-900">Multi-RAG Benchmark – PwC India Advisory</h1>
      <p className="text-sm text-neutral-700">Run <strong>{run.run_id}</strong> · {run.created_at}{run.duration_s ? ` · ${Math.round(run.duration_s)} s` : ""} · {c.n_questions} questions × {ev.engines.length} engines · {c.llm_mode === "llm" ? "LLM judge" : "OFFLINE (lexical proxy judge)"} · rerank {c.rerank_mode} · warm-up {c.warmup}</p>
      <p className="text-[11px] text-neutral-500">Hyperparameters: {Object.entries(c.hyperparams).map(([k, v]) => `${k}=${v}`).join(", ")}. Printed {new Date().toLocaleString()}.</p>
    </header>
  );
}

/** Compact per-question scores for the printed report (the interactive drill-down is hidden on paper). */
export function PrintAppendix({ run, ev }: { run: BenchRun; ev: Evaluation }) {
  const qids = [...new Set(run.results.map((r) => r.qid))];
  return (
    <section aria-label="Per-question scores (print)" className="mt-4 hidden print:block">
      <h3 className="mb-1 text-base font-semibold text-neutral-900">Per-question scores</h3>
      <table className="w-full border-collapse text-left text-[10px]">
        <thead><tr className="border-b border-neutral-400"><th className="py-1 pr-2 font-medium">Question</th><th className="pr-2 font-medium">Type</th>{ev.engines.map((e) => <th key={e} className="pr-2 font-medium">{ENGINE_LABEL[e]}: recall · faith. · ms</th>)}</tr></thead>
        <tbody>{qids.map((q) => { const rs = run.results.filter((r) => r.qid === q), f = rs[0]!; return (
          <tr key={q} className="border-b border-neutral-200 align-top break-inside-avoid"><td className="py-0.5 pr-2"><span className="font-mono">{q}</span> {f.question.slice(0, 110)}</td><td className="pr-2">{TYPE_LABEL[f.type as keyof typeof TYPE_LABEL] ?? f.type}</td>
            {ev.engines.map((e) => { const r = rs.find((x) => x.engine === e); return <td key={e} className="pr-2 tabular-nums">{!r ? "—" : r.error ? "failed" : `${pct(r.recall, 0)} · ${run.config.llm_mode === "offline" ? "n/a" : pct(r.faithfulness, 0)} · ${ms(r.timings?.total_ms)}`}</td>; })}</tr>); })}</tbody>
      </table>
    </section>
  );
}
