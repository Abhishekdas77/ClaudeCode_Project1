import { create } from "zustand";
import { api, type Schemas } from "../api/client";
import { AREA_IDS, QUESTION_TYPES, type BenchRun, type ReferenceExpectations, type RunSummary } from "../benchmark/types";
import { ApiFailure, call, failureFromThrown, postStream } from "../lib/http";
import { parseSse } from "../lib/sse";
import { toUiError, type UiError } from "./useIngestStore";

type Remote<T> = { state: "idle" | "loading" } | { state: "ok"; data: T } | { state: "error"; error: UiError };
export interface GoldQ {
  qid: string;
  question: string;
  practice_area: string;
  type: string;
  ground_truth_answer?: string;
}
export interface Form {
  areas: string[];
  types: string[];
  /** stratified sample size; null = every matching question */
  limit: number | null;
  warmup: number;
}
export type LiveActivity = "idle" | "running" | "done" | "error" | "cancelled";
export interface Live {
  activity: LiveActivity;
  runId?: string;
  done: number;
  total: number;
  startedAt?: number;
  /** most recent progress lines */
  log: string[];
  error?: UiError;
}

/** How many gold questions the form selects (before the stratified `limit`), and how many will actually run. */
export function selection(form: Form, gold: readonly GoldQ[]): { matching: number; running: number } {
  const matching = gold.filter((q) => form.areas.includes(q.practice_area) && form.types.includes(q.type)).length;
  return { matching, running: form.limit === null ? matching : Math.min(form.limit, matching) };
}

interface BenchmarkState {
  runs: Remote<RunSummary[]>;
  reference: { state: "idle" | "ok" | "missing" | "error"; data?: ReferenceExpectations };
  gold: { state: "idle" | "loading" | "ok" | "unavailable" | "error"; questions: GoldQ[] };
  selected: { runId: string | null; state: "idle" | "loading" | "ok" | "error"; run?: BenchRun; error?: UiError };
  form: Form;
  live: Live;
  loadRuns: () => Promise<void>;
  loadReference: () => Promise<void>;
  loadGold: () => Promise<void>;
  selectRun: (runId: string) => Promise<void>;
  setForm: (patch: Partial<Form>) => void;
  startRun: () => Promise<void>;
  stopWatching: () => void;
}

let controller: AbortController | null = null;
const LOG_LINES = 40;
export const DEFAULT_FORM = (): Form => ({ areas: [...AREA_IDS], types: [...QUESTION_TYPES], limit: 6, warmup: 1 });

export const useBenchmarkStore = create<BenchmarkState>()((set, get) => ({
  runs: { state: "idle" },
  reference: { state: "idle" },
  gold: { state: "idle", questions: [] },
  selected: { runId: null, state: "idle" },
  form: DEFAULT_FORM(),
  live: { activity: "idle", done: 0, total: 0, log: [] },

  loadRuns: async () => {
    if (get().runs.state !== "ok") set({ runs: { state: "loading" } });
    try {
      set({ runs: { state: "ok", data: (await call<{ runs: RunSummary[] }>(() => api.GET("/api/benchmark/results"))).runs } });
    } catch (e) {
      set({ runs: { state: "error", error: toUiError(failureFromThrown(e)) } });
    }
  },

  loadReference: async () => {
    if (get().reference.state === "ok") return;
    try {
      set({ reference: { state: "ok", data: await call<ReferenceExpectations>(() => api.GET("/api/benchmark/reference")) } });
    } catch (e) {
      // a missing reference file just means there is nothing to compare with: the tab works without it
      set({ reference: { state: failureFromThrown(e).code === "reference_not_found" ? "missing" : "error" } });
    }
  },

  loadGold: async () => {
    if (get().gold.state === "ok" || get().gold.state === "loading") return;
    set({ gold: { state: "loading", questions: [] } });
    try {
      const g = await call<{ available: boolean; questions: GoldQ[] }>(() => api.GET("/api/eval/questions"));
      set({ gold: { state: g.available ? "ok" : "unavailable", questions: g.questions } });
    } catch {
      set({ gold: { state: "error", questions: [] } });
    }
  },

  selectRun: async (runId) => {
    set({ selected: { runId, state: "loading" } });
    try {
      const run = await call<BenchRun & { status?: string }>(() => api.GET("/api/benchmark/results/{run_id}", { params: { path: { run_id: runId }, query: { detail: true } } }));
      if (!Array.isArray(run.results)) throw new ApiFailure(202, "run_in_progress", "This run is still in progress", undefined);
      if (get().selected.runId === runId) set({ selected: { runId, state: "ok", run } });
    } catch (e) {
      if (get().selected.runId === runId) set({ selected: { runId, state: "error", error: toUiError(failureFromThrown(e)) } });
    }
  },

  setForm: (patch) => set((s) => ({ form: { ...s.form, ...patch } })),

  startRun: async () => {
    if (get().live.activity === "running") return;
    const { form, gold } = get();
    const sel = selection(form, gold.questions);
    if (gold.state === "ok" && sel.running === 0) {
      set({ live: { activity: "error", done: 0, total: 0, log: [], error: { code: "no_questions", message: "No question matches the selected practice areas and question types" } } });
      return;
    }
    controller = new AbortController();
    set({ live: { activity: "running", done: 0, total: 0, startedAt: Date.now(), log: [] } });
    const patch = (f: (l: Live) => Partial<Live>) => set((s) => ({ live: { ...s.live, ...f(s.live) } }));
    const body: Schemas["BenchmarkRequest"] = {
      practice_areas: form.areas.length < AREA_IDS.length ? (form.areas as never) : undefined,
      question_types: form.types.length < QUESTION_TYPES.length ? (form.types as never) : undefined,
      limit: form.limit ?? undefined, warmup: form.warmup,
    };
    try {
      const stream = await postStream("/api/benchmark/run?stream=true", { body: JSON.stringify(body), headers: { "content-type": "application/json" }, signal: controller.signal });
      let finished = false;
      for await (const e of parseSse(stream)) {
        if (e.event === "progress") {
          const d = e.data as { message: string; done: number; total: number; run_id: string };
          patch((l) => ({ runId: d.run_id, done: d.done, total: d.total, log: [...l.log, d.message].slice(-LOG_LINES) }));
        } else if (e.event === "done") {
          finished = true;
          const d = e.data as { run_id: string };
          patch(() => ({ activity: "done", runId: d.run_id }));
          await get().loadRuns();
          await get().selectRun(d.run_id);
        } else if (e.event === "error") {
          finished = true;
          const d = e.data as { code?: string; message?: string };
          patch(() => ({ activity: "error", error: { code: d.code ?? "benchmark_failed", message: d.message ?? "The benchmark failed" } }));
        }
      }
      if (!finished) throw new ApiFailure(0, "stream_ended", "The connection closed before the benchmark finished. It may still be running on the server: reload the list in a few minutes.");
    } catch (e) {
      const f = failureFromThrown(e);
      patch(() => (f.code === "aborted" ? { activity: "cancelled" } : { activity: "error", error: toUiError(f) }));
    }
  },

  stopWatching: () => controller?.abort(),
}));

export function resetBenchmarkStoreForTests(): void {
  controller = null;
  useBenchmarkStore.setState({ runs: { state: "idle" }, reference: { state: "idle" }, gold: { state: "idle", questions: [] }, selected: { runId: null, state: "idle" }, form: DEFAULT_FORM(), live: { activity: "idle", done: 0, total: 0, log: [] } });
}
