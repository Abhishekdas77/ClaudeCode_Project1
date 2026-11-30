import type { Evaluation } from "../../benchmark/evaluation";
import { Badge } from "./Primitives";

/** The honest summary: what the numbers say (including where they disagree with the reference), and what limits them. */
export function VerdictCard({ ev }: { ev: Evaluation }) {
  return (
    <section aria-label="Verdict" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm print:break-inside-avoid">
      <div className="flex flex-wrap items-center gap-2"><h3 className="text-base font-semibold text-neutral-900">Verdict</h3>{ev.mode === "offline" && <Badge tone="warn" title="Answers came from an extractive stand-in; faithfulness from a lexical proxy">offline run</Badge>}</div>
      <p className="mt-1.5 text-base font-medium text-neutral-900">{ev.verdict.headline}</p>
      <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-neutral-800">{ev.verdict.bullets.map((b, i) => <li key={i}>{b}</li>)}</ul>
      <div className="mt-3 rounded-md bg-neutral-50 p-3"><p className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Limits of this result</p>
        <ul className="mt-1 list-disc space-y-0.5 pl-5 text-xs text-neutral-700">{ev.verdict.caveats.map((c, i) => <li key={i}>{c}</li>)}</ul></div>
    </section>
  );
}
