import type { Citation } from "../api/responses";
import { describeSource } from "../lib/citations";
import { ENGINES } from "../store/useAppStore";
import { useChatStore, type EngineRun, type Turn } from "../store/useChatStore";
import { AnswerFooter } from "./AnswerFooter";
import { Markdown } from "./Markdown";
import { RunProgress } from "./RunProgress";

const STATUS: Record<EngineRun["status"], { text: string; cls: string }> = {
  queued: { text: "Queued", cls: "bg-neutral-100 text-neutral-600" },
  running: { text: "Running", cls: "bg-accent-50 text-accent-700" },
  done: { text: "Done", cls: "bg-emerald-50 text-emerald-700" },
  error: { text: "Failed", cls: "bg-red-50 text-red-700" },
  cancelled: { text: "Stopped", cls: "bg-neutral-100 text-neutral-600" },
};

export function AnswerCard({ turn, run }: { turn: Turn; run: EngineRun }) {
  const open = useChatStore((s) => s.open);
  const openCitation = useChatStore((s) => s.openCitation);
  const retry = useChatStore((s) => s.retry);
  const busy = useChatStore((s) => s.busy);
  const label = ENGINES.find((e) => e.value === run.engine)?.label ?? run.engine;
  const st = STATUS[run.status];
  const onOpen = (c: Citation) => openCitation({ chunkId: c.chunk_id, doc: c.doc, page: c.page, section: c.section, tag: c.tag });
  const r = run.result;

  return (
    <article aria-label={`${label} answer`} aria-busy={run.status === "running"} className="flex min-w-0 flex-col rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <header className="mb-3 flex items-center justify-between">
        <h4 className="text-sm font-semibold text-neutral-900">{label}</h4>
        <span className="flex items-center gap-1.5">
          {r?.effective?.selection_applied && (
            <span title="Graph traversal and entity linking were limited to the selection made in the Knowledge Graph tab" className="rounded-full border border-accent-600 px-2 py-0.5 text-xs font-medium text-accent-700">Graph scope active</span>
          )}
          <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${st.cls}`}>{st.text}</span>
        </span>
      </header>

      {run.status === "queued" && <p className="text-sm text-neutral-500">Waiting for the previous engine to finish, so timings are not skewed by running at the same time.</p>}
      {run.status === "running" && <RunProgress nodes={run.nodes} />}
      {run.status === "cancelled" && <p className="text-sm text-neutral-500">Stopped before an answer was produced. The server may still finish the run.</p>}

      {run.status === "error" && run.error && (
        <div role="alert" className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800">
          <p className="font-medium">{run.error.message}</p>
          {run.error.hint && <p className="mt-1 text-red-700">{run.error.hint}</p>}
          <p className="mt-1 font-mono text-[11px] text-red-600">{run.error.code}{run.error.requestId ? ` · request ${run.error.requestId}` : ""}</p>
          <button type="button" disabled={busy} onClick={() => void retry(turn.id, run.engine)} className="mt-2 rounded bg-red-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-red-700 disabled:opacity-50">Retry</button>
        </div>
      )}

      {run.status === "done" && r && (
        <>
          {r.answer.trim() ? (
            <Markdown text={r.answer} citations={r.citations} activeChunkId={open?.chunkId ?? null} onOpenCitation={onOpen} />
          ) : (
            <p className="text-sm italic text-neutral-500">No answer was generated for this run.</p>
          )}
          {r.citations.length > 0 && (
            <section aria-label="Sources" className="mt-4">
              <h5 className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Sources ({r.citations.length})</h5>
              <ol className="mt-1.5 space-y-1">
                {r.citations.map((c, i) => (
                  <li key={c.citation_id}>
                    <button type="button" onClick={() => onOpen(c)} className="group flex w-full items-start gap-2 rounded px-1.5 py-1 text-left text-xs hover:bg-neutral-50">
                      <span className="mt-px inline-flex h-4 min-w-4 items-center justify-center rounded bg-accent-50 px-1 font-semibold text-accent-700 ring-1 ring-accent-100">{i + 1}</span>
                      <span className="min-w-0">
                        <span className="block break-words font-medium text-neutral-800 group-hover:text-accent-700">{describeSource(c)}</span>
                        <span className="line-clamp-2 text-neutral-500">{c.snippet}</span>
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          )}
          <AnswerFooter result={r} />
        </>
      )}
    </article>
  );
}
