import type { Evaluation } from "../../benchmark/evaluation";
import { download, safeName, toCsv, toJson, toMarkdown, toSummaryCsv } from "../../benchmark/export";
import type { BenchRun } from "../../benchmark/types";

/** (f) Downloads (CSV per question, CSV summary, JSON, Markdown report) and the printable report (browser print = PDF). */
export function ExportBar({ run, ev }: { run: BenchRun; ev: Evaluation }) {
  const base = `benchmark-${safeName(run.run_id)}`;
  const btn = "rounded-md border border-neutral-300 bg-white px-3 py-1.5 text-sm font-medium text-neutral-800 hover:bg-neutral-50";
  return (
    <div role="group" aria-label="Export" className="flex flex-wrap items-center gap-2">
      <span className="mr-1 text-xs font-semibold uppercase tracking-wide text-neutral-500">Export</span>
      <button type="button" className={btn} onClick={() => download(`${base}-questions.csv`, "text/csv", toCsv(run))}>CSV · per question</button>
      <button type="button" className={btn} onClick={() => download(`${base}-summary.csv`, "text/csv", toSummaryCsv(ev))}>CSV · summary</button>
      <button type="button" className={btn} onClick={() => download(`${base}.json`, "application/json", toJson(run, ev))}>JSON</button>
      <button type="button" className={btn} onClick={() => download(`${base}-report.md`, "text/markdown", toMarkdown(run, ev))}>Markdown report</button>
      <button type="button" className={btn + " border-accent-600 text-accent-700"} onClick={() => window.print()} title="Opens the print dialog with a clean report layout: choose “Save as PDF”">Print / save as PDF</button>
    </div>
  );
}
