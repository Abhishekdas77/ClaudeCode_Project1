import { useRef, useState, type DragEvent } from "react";
import { formatBytes, ACCEPTED_EXTENSIONS } from "../lib/files";
import { PRACTICE_AREAS } from "../store/useAppStore";
import { useIngestStore, type FileItem, type PracticeTag } from "../store/useIngestStore";
import { StepIndicator } from "./StepIndicator";

const STATUS_TEXT: Record<FileItem["status"], string> = {
  rejected: "Not uploaded",
  queued: "Queued",
  uploading: "Uploading…",
  ingesting: "Ingesting",
  done: "Indexed",
  error: "Failed",
};
const STATUS_CLS: Record<FileItem["status"], string> = {
  rejected: "bg-red-50 text-red-700",
  queued: "bg-neutral-100 text-neutral-600",
  uploading: "bg-accent-50 text-accent-700",
  ingesting: "bg-accent-50 text-accent-700",
  done: "bg-emerald-50 text-emerald-700",
  error: "bg-red-50 text-red-700",
};

function Stats({ f }: { f: FileItem }) {
  const s = f.stats;
  if (!s || f.status !== "done") return null;
  const cells: [string, string | number][] = [
    ["Chunks", s.chunks],
    ["Entities", s.entities],
    ["Relations", s.relations],
    ["Avg tokens", s.avg_tokens_per_chunk],
    ["Max tokens", s.max_tokens_per_chunk],
  ];
  return (
    <div className="mt-2 rounded bg-neutral-50 p-2">
      <dl className="grid grid-cols-3 gap-x-3 gap-y-1.5 text-xs">
        {cells.map(([k, v]) => (
          <div key={k}><dt className="text-[11px] text-neutral-500">{k}</dt><dd className="tabular-nums text-sm font-semibold text-neutral-900">{v}</dd></div>
        ))}
      </dl>
      <p className="mt-1.5 text-[11px] text-neutral-500">Extractor: {s.extractor}</p>
      {s.extraction_errors > 0 && <p className="mt-1 text-[11px] font-medium text-amber-700">⚠ {s.extraction_errors} chunk(s) could not be entity-extracted</p>}
    </div>
  );
}

function FileRow({ f }: { f: FileItem }) {
  const remove = useIngestStore((s) => s.removeFile);
  const active = f.status === "uploading" || f.status === "ingesting";
  return (
    <li className="rounded-md border border-neutral-200 bg-white p-3">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="truncate text-sm font-medium text-neutral-900" title={f.name}>{f.name}</p>
          <p className="text-xs text-neutral-500">{formatBytes(f.size)}</p>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${STATUS_CLS[f.status]}`}>{STATUS_TEXT[f.status]}</span>
          {!active && <button type="button" onClick={() => remove(f.id)} aria-label={`Remove ${f.name}`} className="rounded p-0.5 text-neutral-400 hover:bg-neutral-100 hover:text-neutral-700">✕</button>}
        </div>
      </div>
      {f.status !== "rejected" && <div className="mt-2.5"><StepIndicator steps={f.steps} /></div>}
      {f.error && (
        <div role="alert" className="mt-2 rounded border border-red-200 bg-red-50 px-2 py-1.5 text-xs text-red-800">
          <p className="font-medium">{f.error.message}</p>
          {f.error.hint && <p className="mt-0.5 text-red-700">{f.error.hint}</p>}
        </div>
      )}
      <Stats f={f} />
    </li>
  );
}

export function Uploader() {
  const { files, tag, running, setTag, addFiles, start, cancel, clearFinished } = useIngestStore();
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const queued = files.filter((f) => f.status === "queued").length;
  const finished = files.some((f) => ["done", "error", "rejected"].includes(f.status));

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (e.dataTransfer.files.length) addFiles([...e.dataTransfer.files]);
  };

  return (
    <section aria-label="Upload documents" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-neutral-900">Upload documents</h3>

      <div
        role="button"
        tabIndex={0}
        aria-label="Drop PDF, DOCX or JSON files here, or press Enter to browse"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), input.current?.click())}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={"mt-3 flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-6 text-center transition-colors " + (over ? "border-accent-600 bg-accent-50" : "border-neutral-300 bg-neutral-50 hover:border-neutral-400")}
      >
        <svg aria-hidden viewBox="0 0 24 24" className="h-7 w-7 text-neutral-400" fill="none" stroke="currentColor" strokeWidth="1.5"><path d="M12 16V4m0 0L8 8m4-4 4 4M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" strokeLinecap="round" strokeLinejoin="round" /></svg>
        <p className="mt-2 text-sm font-medium text-neutral-800">{over ? "Release to add the files" : "Drag & drop files here"}</p>
        <p className="text-xs text-neutral-500">or <span className="font-medium text-accent-700 underline">browse</span> · PDF, DOCX, JSON · up to 50 MB each</p>
        <input ref={input} type="file" multiple hidden accept={ACCEPTED_EXTENSIONS.join(",")} onChange={(e) => { addFiles([...(e.target.files ?? [])]); e.target.value = ""; }} />
      </div>

      <div className="mt-3 flex items-center gap-2">
        <label htmlFor="ingest-tag" className="shrink-0 text-xs text-neutral-600">Tag as</label>
        <select id="ingest-tag" value={tag} disabled={running} onChange={(e) => setTag(e.target.value as PracticeTag)} className="min-w-0 flex-1 rounded-md border border-neutral-300 bg-white px-2 py-1.5 text-sm">
          <option value="auto">Auto (from file name)</option>
          {PRACTICE_AREAS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
        </select>
      </div>

      {files.length === 0 ? (
        <p className="mt-4 text-center text-xs text-neutral-500">No files selected yet.</p>
      ) : (
        <>
          <ul className="mt-4 space-y-2.5" aria-live="polite">{files.map((f) => <FileRow key={f.id} f={f} />)}</ul>
          <div className="mt-3 flex items-center justify-between gap-2">
            <button type="button" onClick={clearFinished} disabled={!finished} className="text-xs font-medium text-neutral-500 hover:text-neutral-900 disabled:opacity-40">Clear finished</button>
            <div className="flex gap-2">
              {running && <button type="button" onClick={cancel} className="rounded-md border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-700 hover:bg-neutral-50">Cancel</button>}
              <button type="button" onClick={() => void start()} disabled={running || queued === 0} className="rounded-md bg-accent-600 px-3.5 py-1.5 text-sm font-medium text-white hover:bg-accent-700 disabled:cursor-not-allowed disabled:opacity-40">
                {running ? "Ingesting…" : queued ? `Ingest ${queued} file${queued > 1 ? "s" : ""}` : "Nothing to ingest"}
              </button>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
