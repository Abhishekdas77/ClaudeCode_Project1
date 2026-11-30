import { create } from "zustand";
import { api, type PracticeArea } from "../api/client";
import type { DocumentsResponse, IngestStats, StepEvent } from "../api/responses";
import { checkFile } from "../lib/files";
import { ApiFailure, call, failureFromThrown, hintFor, postStream } from "../lib/http";
import { parseSse } from "../lib/sse";
import { applyStepEvent, failActiveStep, initialSteps, type StepState } from "./ingestReducer";

export type FileStatus = "rejected" | "queued" | "uploading" | "ingesting" | "done" | "error";
export type PracticeTag = "auto" | PracticeArea;

export interface UiError {
  code: string;
  message: string;
  hint?: string;
  requestId?: string | null;
  /** structured extras from the server (e.g. the list of missing files) */
  details?: unknown;
}
export const toUiError = (f: ApiFailure): UiError => ({ code: f.code, message: f.message, hint: hintFor(f), requestId: f.requestId, details: f.details });

export interface FileItem {
  id: string;
  name: string;
  size: number;
  status: FileStatus;
  steps: StepState[];
  stats?: IngestStats;
  error?: UiError;
}

type DocsState = { state: "idle" | "loading" } | { state: "ok"; data: DocumentsResponse } | { state: "error"; error: UiError };

interface IngestState {
  files: FileItem[];
  tag: PracticeTag;
  running: boolean;
  docs: DocsState;
  setTag: (t: PracticeTag) => void;
  addFiles: (files: File[]) => void;
  removeFile: (id: string) => void;
  clearFinished: () => void;
  start: () => Promise<void>;
  cancel: () => void;
  refreshDocuments: () => Promise<void>;
}

// File objects and the abort controller are not UI state; keep them out of the store.
const blobs = new Map<string, File>();
let controller: AbortController | null = null;
let seq = 0;

export const useIngestStore = create<IngestState>()((set, get) => {
  const patch = (id: string, p: Partial<FileItem> | ((f: FileItem) => Partial<FileItem>)) =>
    set((s) => ({ files: s.files.map((f) => (f.id === id ? { ...f, ...(typeof p === "function" ? p(f) : p) } : f)) }));

  /** Upload one file as its own job so the six steps below are truly that file's. */
  async function ingestOne(item: FileItem, signal: AbortSignal): Promise<void> {
    const file = blobs.get(item.id)!;
    patch(item.id, { status: "uploading", steps: initialSteps(), error: undefined });
    try {
      const form = new FormData();
      form.append("files", file, file.name);
      form.append("practice_area", get().tag);
      const body = await postStream("/api/ingest?stream=true", { body: form, signal });
      patch(item.id, { status: "ingesting" });
      let finished = false;
      for await (const e of parseSse(body)) {
        if (e.event === "step") patch(item.id, (f) => ({ steps: applyStepEvent(f.steps, e.data as StepEvent) }));
        else if (e.event === "done") {
          const stats = e.data as IngestStats;
          finished = true;
          // A job can finish "successfully" having skipped the file (loader failure / no text).
          if (stats.documents === 0 || stats.skipped_files?.includes(file.name))
            patch(item.id, (f) => ({ status: "error", stats, steps: failActiveStep(f.steps), error: { code: "no_content", message: "No text could be extracted from this file", hint: "Scanned PDFs need OCR; check that the file is not empty or protected." } }));
          else patch(item.id, (f) => ({ status: "done", stats, steps: f.steps.map((s) => (s.status === "done" ? s : { ...s, status: "done" as const })) }));
        } else if (e.event === "error") {
          const err = e.data as { code?: string; message?: string };
          finished = true;
          patch(item.id, (f) => ({ status: "error", steps: failActiveStep(f.steps), error: { code: err.code ?? "ingest_failed", message: err.message ?? "Ingestion failed" } }));
        }
      }
      if (!finished) throw new ApiFailure(0, "stream_ended", "The connection closed before ingestion finished");
    } catch (e) {
      const f = failureFromThrown(e);
      patch(item.id, (cur) => ({
        status: "error",
        steps: failActiveStep(cur.steps),
        error: f.code === "aborted" ? { code: "aborted", message: "Cancelled in the browser", hint: "The server may still finish ingesting this file." } : toUiError(f),
      }));
    } finally {
      blobs.delete(item.id);
    }
  }

  return {
    files: [],
    tag: "auto",
    running: false,
    docs: { state: "idle" },
    setTag: (tag) => set({ tag }),

    addFiles: (list) => {
      const known = new Set(get().files.filter((f) => f.status === "queued").map((f) => `${f.name}:${f.size}`));
      const items: FileItem[] = list.map((file) => {
        const id = `f${++seq}`;
        const check = checkFile(file);
        const base = { id, name: file.name, size: file.size, steps: initialSteps() };
        if (!check.ok) return { ...base, status: "rejected", error: { code: "rejected", message: check.reason } };
        if (known.has(`${file.name}:${file.size}`)) return { ...base, status: "rejected", error: { code: "duplicate", message: "Already in the queue" } };
        known.add(`${file.name}:${file.size}`);
        blobs.set(id, file);
        return { ...base, status: "queued" };
      });
      set((s) => ({ files: [...s.files, ...items] }));
    },

    removeFile: (id) => {
      blobs.delete(id);
      set((s) => ({ files: s.files.filter((f) => f.id !== id || f.status === "uploading" || f.status === "ingesting") }));
    },

    clearFinished: () => set((s) => ({ files: s.files.filter((f) => f.status === "queued" || f.status === "uploading" || f.status === "ingesting") })),

    start: async () => {
      if (get().running) return;
      controller = new AbortController();
      const { signal } = controller;
      set({ running: true });
      try {
        for (;;) {
          const next = get().files.find((f) => f.status === "queued");
          if (!next || signal.aborted) break;
          await ingestOne(next, signal);
          await get().refreshDocuments();
        }
      } finally {
        // Anything still queued after a cancel stays queued so the user can resume.
        set({ running: false });
        controller = null;
      }
    },

    cancel: () => controller?.abort(),

    refreshDocuments: async () => {
      if (get().docs.state !== "ok") set({ docs: { state: "loading" } });
      try {
        set({ docs: { state: "ok", data: await call<DocumentsResponse>(() => api.GET("/api/documents")) } });
      } catch (e) {
        set({ docs: { state: "error", error: toUiError(failureFromThrown(e)) } });
      }
    },
  };
});
