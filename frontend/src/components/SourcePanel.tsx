import { useEffect, useRef } from "react";
import { describeSource } from "../lib/citations";
import { useChatStore } from "../store/useChatStore";

/** Non-modal right-hand drawer with the full source chunk behind a citation. Esc closes it. */
export function SourcePanel() {
  const open = useChatStore((s) => s.open);
  const chunk = useChatStore((s) => (s.open ? s.chunks[s.open.chunkId] : undefined));
  const close = useChatStore((s) => s.closeCitation);
  const openCitation = useChatStore((s) => s.openCitation);
  const closeBtn = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    closeBtn.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open?.chunkId, close]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!open) return null;
  const c = chunk?.state === "ok" ? chunk.chunk : null;
  return (
    <aside role="complementary" aria-label="Source passage" className="fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-neutral-200 bg-white shadow-2xl">
      <header className="flex items-start justify-between gap-3 border-b border-neutral-200 bg-neutral-50 px-5 py-4">
        <div className="min-w-0">
          <p className="text-xs font-medium uppercase tracking-wide text-accent-700">Source passage</p>
          <h2 className="mt-0.5 break-words text-base font-semibold text-neutral-900">{c?.filename ?? open.doc}</h2>
        </div>
        <button ref={closeBtn} type="button" onClick={close} aria-label="Close source panel" className="rounded p-1 text-neutral-500 hover:bg-neutral-200 hover:text-neutral-900">
          <svg aria-hidden viewBox="0 0 20 20" className="h-5 w-5" fill="currentColor"><path d="M5.3 4.3 10 9l4.7-4.7 1 1L11 10l4.7 4.7-1 1L10 11l-4.7 4.7-1-1L9 10 4.3 5.3z" /></svg>
        </button>
      </header>

      <div className="flex-1 overflow-y-auto px-5 py-4">
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
          <dt className="text-neutral-500">Document</dt>
          <dd className="break-words font-medium text-neutral-900">{open.doc}</dd>
          <dt className="text-neutral-500">Page</dt>
          <dd className="font-medium text-neutral-900">{c?.page ?? open.page ?? "n/a"}</dd>
          <dt className="text-neutral-500">Cited section</dt>
          <dd className="break-words font-medium text-neutral-900">{c?.section ?? open.section ?? "n/a"}</dd>
          {c && (c.sections ?? []).length > 1 && (<><dt className="text-neutral-500">All sections</dt><dd className="break-words text-neutral-900">{(c.sections ?? []).join(" · ")}</dd></>)}
          {c?.practice_area && (<><dt className="text-neutral-500">Practice area</dt><dd className="font-medium text-neutral-900">{c.practice_area}</dd></>)}
          {c?.token_count != null && (<><dt className="text-neutral-500">Length</dt><dd className="font-medium text-neutral-900">{c.token_count} tokens</dd></>)}
        </dl>
        <p className="mt-3 break-all rounded bg-neutral-100 px-2 py-1 font-mono text-[11px] text-neutral-600" title="Citation tag as it appears in the answer">{open.tag}</p>

        <h3 className="mt-5 text-xs font-semibold uppercase tracking-wide text-neutral-500">Full passage</h3>
        {(!chunk || chunk.state === "loading") && (
          <div role="status" aria-label="Loading passage" className="mt-2 animate-pulse space-y-2">
            {[100, 95, 100, 80, 90, 60].map((w, i) => <div key={i} className="h-3 rounded bg-neutral-200" style={{ width: `${w}%` }} />)}
          </div>
        )}
        {chunk?.state === "error" && (
          <div role="alert" className="mt-2 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-800">
            <p className="font-medium">Could not load the passage</p>
            <p className="mt-0.5">{chunk.error.message}</p>
            {chunk.error.hint && <p className="mt-1 text-red-700">{chunk.error.hint}</p>}
            <button type="button" onClick={() => openCitation(open)} className="mt-2 rounded bg-red-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-red-700">Retry</button>
          </div>
        )}
        {c && <p className="mt-2 whitespace-pre-wrap break-words rounded-md border border-neutral-200 bg-white p-3 text-sm leading-relaxed text-neutral-800">{c.text}</p>}
        {c && <p className="mt-3 text-xs text-neutral-500">{describeSource({ doc: open.doc, page: open.page, section: open.section })}{c.ingested_at ? ` · ingested ${new Date(c.ingested_at).toLocaleString()}` : ""}</p>}
      </div>
    </aside>
  );
}
