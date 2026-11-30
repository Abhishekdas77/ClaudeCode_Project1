import type { ChatResult } from "../api/responses";
import { formatMs, latencyBuckets } from "../store/chatReducer";

// Distinguishable without colour: every segment is also listed with its label and value.
const SHADES: Record<string, string> = {
  retrieval_ms: "bg-neutral-700",
  graph_traversal_ms: "bg-neutral-400",
  llm_ms: "bg-accent-600",
  other_ms: "bg-neutral-300",
};

/** Per-answer footer: measured latency split, gap-disclosure badge, citation checks. All values come from the run. */
export function AnswerFooter({ result }: { result: ChatResult }) {
  const { buckets, total } = latencyBuckets(result.timings);
  const sum = buckets.reduce((a, b) => a + b.ms, 0);
  const gaps = result.gaps;
  return (
    <footer className="mt-4 space-y-3 border-t border-neutral-200 pt-3 text-xs text-neutral-600">
      {(gaps.length > 0 || result.citation_warnings.length > 0 || result.errors.length > 0) && (
        <div className="flex flex-wrap gap-2">
          {gaps.length > 0 && (
            <details className="rounded-md border border-amber-300 bg-amber-50 text-amber-900">
              <summary className="cursor-pointer select-none px-2 py-1 font-medium">
                <span aria-hidden>⚠ </span>Evidence gap{gaps.length > 1 ? `s (${gaps.length})` : ""}
              </summary>
              <ul className="list-disc space-y-1 px-2 pb-2 pl-6">{gaps.map((g, i) => <li key={i}>{g}</li>)}</ul>
            </details>
          )}
          {result.citation_warnings.length > 0 && (
            <details className="rounded-md border border-neutral-300 bg-neutral-50">
              <summary className="cursor-pointer select-none px-2 py-1 font-medium">Citation check ({result.citation_warnings.length})</summary>
              <ul className="list-disc space-y-1 px-2 pb-2 pl-6">{result.citation_warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
            </details>
          )}
          {result.errors.length > 0 && (
            <details className="rounded-md border border-red-300 bg-red-50 text-red-900">
              <summary className="cursor-pointer select-none px-2 py-1 font-medium">Engine errors ({result.errors.length})</summary>
              <ul className="list-disc space-y-1 px-2 pb-2 pl-6">{result.errors.map((w, i) => <li key={i}>{w}</li>)}</ul>
            </details>
          )}
        </div>
      )}

      {buckets.length > 0 && (
        <div>
          <div className="flex items-baseline justify-between">
            <span className="font-medium text-neutral-800">Latency</span>
            {total != null && <span className="tabular-nums font-semibold text-neutral-900">{formatMs(total)} total</span>}
          </div>
          {sum > 0 && (
            <div className="mt-1.5 flex h-2 overflow-hidden rounded-full bg-neutral-100" role="img" aria-label={buckets.map((b) => `${b.label} ${formatMs(b.ms)}`).join(", ")}>
              {buckets.filter((b) => b.ms > 0).map((b) => <div key={b.key} className={SHADES[b.key]} style={{ width: `${(b.ms / sum) * 100}%` }} />)}
            </div>
          )}
          <ul className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1">
            {buckets.map((b) => (
              <li key={b.key} className="flex items-center gap-1.5">
                <span aria-hidden className={`h-2 w-2 rounded-sm ${SHADES[b.key]}`} />
                {b.label} <span className="tabular-nums font-medium text-neutral-800">{formatMs(b.ms)}</span>
              </li>
            ))}
          </ul>
          <p className="mt-1 text-[11px] text-neutral-500">{result.timings_note}. Cold model loads can dominate a first run.</p>
        </div>
      )}
    </footer>
  );
}
