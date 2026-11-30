import type { NodeProgress } from "../store/chatReducer";
import { formatMs, nodeLabel } from "../store/chatReducer";

const ICON: Record<NodeProgress["status"], { glyph: string; cls: string; word: string }> = {
  started: { glyph: "●", cls: "animate-pulse text-accent-600", word: "running" },
  ok: { glyph: "✓", cls: "text-emerald-600", word: "done" },
  skipped: { glyph: "–", cls: "text-neutral-400", word: "skipped" },
  error: { glyph: "✕", cls: "text-red-600", word: "failed" },
};

/** Live workflow progress from the SSE `node` events, plus a placeholder while the answer is produced. */
export function RunProgress({ nodes }: { nodes: NodeProgress[] }) {
  return (
    <div role="status" aria-live="polite">
      {nodes.length === 0 ? (
        <p className="text-sm text-neutral-500">Starting…</p>
      ) : (
        <ol className="flex flex-wrap gap-1.5">
          {nodes.map((n) => {
            const i = ICON[n.status];
            return (
              <li key={n.node} className="flex items-center gap-1.5 rounded-full border border-neutral-200 bg-neutral-50 px-2.5 py-0.5 text-xs text-neutral-700">
                <span aria-hidden className={i.cls}>{i.glyph}</span>
                <span>{nodeLabel(n.node)}</span>
                <span className="sr-only">{i.word}</span>
                {n.duration_ms != null && n.status !== "started" && <span className="tabular-nums text-neutral-400">{formatMs(n.duration_ms)}</span>}
              </li>
            );
          })}
        </ol>
      )}
      <div className="mt-4 animate-pulse space-y-2" aria-hidden>
        <div className="h-3 w-11/12 rounded bg-neutral-200" />
        <div className="h-3 w-full rounded bg-neutral-200" />
        <div className="h-3 w-8/12 rounded bg-neutral-200" />
      </div>
    </div>
  );
}
