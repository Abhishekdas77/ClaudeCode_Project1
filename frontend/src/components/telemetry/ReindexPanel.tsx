import type { HyperparamsResponse } from "../../api/responses";
import { useTelemetryStore } from "../../store/useTelemetryStore";
import { StepIndicator } from "../StepIndicator";

const fmt = (c: { chunk_size: number; chunk_overlap: number }) => `${c.chunk_size} / ${c.chunk_overlap}`;

/** Tells the user when the index no longer matches the chunk settings, and runs the re-index. */
export function ReindexPanel({ hp }: { hp: HyperparamsResponse }) {
  const { reindex, askReindex, startReindex } = useTelemetryStore();
  const st = hp.index_state;
  const now = { chunk_size: hp.chunk_size, chunk_overlap: hp.chunk_overlap };
  const busy = reindex.activity === "running";
  const missing = (reindex.error?.details as { missing?: string[] } | undefined)?.missing;

  const message =
    st.state === "none" ? null
    : hp.reindex_required && st.state === "ok" ? <>The index was built with chunk size / overlap <strong>{fmt(st.values[0]!)}</strong> but the setting is now <strong>{fmt(now)}</strong>. Existing chunks are unchanged until you re-index; new uploads already use the new setting.</>
    : hp.reindex_required && st.state === "mixed" ? <>Documents in the index were chunked with different settings ({st.values.map(fmt).join(", ")}{st.unknown_chunks ? `, ${st.unknown_chunks} chunks unrecorded` : ""}). Re-index to make them consistent with <strong>{fmt(now)}</strong>.</>
    : st.state === "unknown" ? <>This index was built before chunk settings were recorded, so it cannot be checked against the current <strong>{fmt(now)}</strong>. Re-index if you are unsure.</>
    : st.state === "mixed" ? <>Part of the index predates recorded chunk settings. Re-index to be sure all of it matches <strong>{fmt(now)}</strong>.</>
    : null;
  if (!message && reindex.activity === "idle") return null;
  const urgent = hp.reindex_required;

  return (
    <section aria-label="Re-index" className={"rounded-lg border p-4 " + (urgent ? "border-accent-600 bg-accent-50" : "border-neutral-300 bg-neutral-50")}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p role="note" className="min-w-0 flex-1 text-sm text-neutral-800"><span aria-hidden className="mr-1.5">{urgent ? "⚠" : "ℹ"}</span>{message ?? (st.state === "ok" && !urgent ? <>The index matches the current chunk size / overlap <strong>{fmt(now)}</strong>.</> : "Re-index")}</p>
        {reindex.activity !== "confirm" && !busy && st.state !== "none" && (
          <button type="button" onClick={() => askReindex(true)} className={"rounded-md px-4 py-1.5 text-sm font-medium " + (urgent ? "bg-accent-600 text-white hover:bg-accent-700" : "border border-neutral-300 bg-white text-neutral-800 hover:bg-neutral-100")}>Re-index {st.chunks > 0 ? "all documents" : ""}</button>
        )}
      </div>

      {reindex.activity === "confirm" && (
        <div role="alertdialog" aria-label="Confirm re-index" className="mt-3 rounded-md border border-neutral-300 bg-white p-3 text-sm text-neutral-800">
          <p>This rebuilds the <strong>entire index</strong> (chunks, embeddings, entities and relations) from the original files with chunk size / overlap <strong>{fmt(now)}</strong>. It can take a while and, when an LLM extracts entities, uses credits. If anything fails the current index is kept.</p>
          <div className="mt-3 flex gap-2">
            <button type="button" onClick={() => void startReindex()} className="rounded-md bg-accent-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-700">Yes, re-index</button>
            <button type="button" onClick={() => askReindex(false)} className="rounded-md border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-700 hover:bg-neutral-50">Cancel</button>
          </div>
        </div>
      )}

      {(busy || reindex.activity === "done" || reindex.activity === "error") && (
        <div className="mt-3 rounded-md border border-neutral-200 bg-white p-3">
          <p role="status" className="text-sm font-medium text-neutral-800">{busy ? "Re-indexing…" : reindex.activity === "done" ? "Re-index finished" : "Re-index failed"}</p>
          <div className="mt-2 max-w-xl"><StepIndicator steps={reindex.steps} /></div>
          {reindex.activity === "done" && reindex.result && (
            <p className="mt-2 text-sm text-neutral-700">{reindex.result.reindexed_documents} documents → {reindex.result.chunks} chunks, {reindex.result.entities} entities, {reindex.result.relations} relations ({reindex.result.extractor}).
              {reindex.result.changed_files.length > 0 && <span className="mt-1 block text-amber-800">⚠ These files changed on disk since they were first ingested, so the new index reflects their current content: {reindex.result.changed_files.join(", ")}.</span>}</p>
          )}
          {reindex.activity === "error" && reindex.error && (
            <div role="alert" className="mt-2 text-sm text-red-800">
              <p className="font-medium">{reindex.error.message}</p>
              {missing && <ul className="mt-1 list-disc pl-5">{missing.map((m) => <li key={m}>{m}</li>)}</ul>}
              {reindex.error.hint && <p className="mt-1 text-red-700">{reindex.error.hint}</p>}
              <button type="button" onClick={() => askReindex(true)} className="mt-2 rounded border border-red-300 px-2.5 py-1 text-xs font-medium text-red-800 hover:bg-red-50">Try again</button>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
