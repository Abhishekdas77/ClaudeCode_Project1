import { useIngestStore } from "../store/useIngestStore";

export function DocumentList() {
  const docs = useIngestStore((s) => s.docs);
  const refresh = useIngestStore((s) => s.refreshDocuments);
  return (
    <section aria-label="Indexed documents" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-neutral-900">Indexed documents{docs.state === "ok" ? ` (${docs.data.documents.length})` : ""}</h3>
        <button type="button" onClick={() => void refresh()} className="text-xs font-medium text-neutral-500 hover:text-neutral-900">Refresh</button>
      </div>
      {(docs.state === "idle" || docs.state === "loading") && (
        <div role="status" aria-label="Loading documents" className="mt-3 animate-pulse space-y-2">{[1, 2, 3].map((i) => <div key={i} className="h-4 rounded bg-neutral-200" />)}</div>
      )}
      {docs.state === "error" && (
        <div role="alert" className="mt-3 rounded border border-red-200 bg-red-50 p-2.5 text-sm text-red-800">
          <p className="font-medium">{docs.error.message}</p>
          {docs.error.hint && <p className="mt-0.5 text-red-700">{docs.error.hint}</p>}
          <button type="button" onClick={() => void refresh()} className="mt-1.5 text-xs font-medium underline">Try again</button>
        </div>
      )}
      {docs.state === "ok" && docs.data.documents.length === 0 && <p className="mt-3 text-sm text-neutral-500">Nothing indexed yet. Upload documents above to get started.</p>}
      {docs.state === "ok" && docs.data.documents.length > 0 && (
        <>
          <ul className="mt-3 max-h-72 divide-y divide-neutral-100 overflow-y-auto">
            {docs.data.documents.map((d) => (
              <li key={d.doc_id} className="flex items-center justify-between gap-2 py-1.5 text-sm">
                <span className="min-w-0 truncate text-neutral-800" title={d.filename ?? d.doc_id}>{d.filename ?? d.doc_id}</span>
                <span className="flex shrink-0 items-center gap-2 text-xs text-neutral-500">
                  {d.practice_area && <span className="rounded bg-neutral-100 px-1.5 py-0.5 uppercase">{d.practice_area}</span>}
                  <span className="tabular-nums">{d.chunks} chunk{d.chunks === 1 ? "" : "s"}</span>
                </span>
              </li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-neutral-500">{docs.data.total_chunks} chunks in the index</p>
        </>
      )}
    </section>
  );
}
