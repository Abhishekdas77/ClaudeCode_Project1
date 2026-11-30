import { create } from "zustand";
import { api, type Schemas } from "../api/client";
import type { HpKey, HyperparamsResponse, KpisResponse, StepEvent } from "../api/responses";
import { ApiFailure, call, failureFromThrown, postStream } from "../lib/http";
import { parseSse } from "../lib/sse";
import { applyStepEvent, failActiveStep, initialSteps, type StepState } from "./ingestReducer";
import { toUiError, type UiError } from "./useIngestStore";

type Remote<T> = { state: "idle" | "loading" } | { state: "ok"; data: T } | { state: "error"; error: UiError };
export type ReindexActivity = "idle" | "confirm" | "running" | "done" | "error";
export interface ReindexState {
  activity: ReindexActivity;
  steps: StepState[];
  result?: { chunks: number; entities: number; relations: number; reindexed_documents: number; changed_files: string[]; extractor: string };
  error?: UiError;
}
export type CardId = "chunking" | "hyde" | "hops" | "rrf";

/** A readable message for the server's validation errors (`details` = [{loc, message}]). */
export function describeFailure(e: UiError): string {
  if (Array.isArray(e.details) && e.details.length)
    return (e.details as { loc?: string[]; message?: string }[]).map((d) => `${(d.loc ?? []).filter((x) => x !== "body").join(".")} ${d.message ?? ""}`.trim()).join("; ");
  return e.message;
}

interface TelemetryState {
  hp: Remote<HyperparamsResponse>;
  kpis: Remote<KpisResponse>;
  /** when the numbers on screen were fetched, and why the latest refresh failed (they are then stale) */
  kpisAt: number | null;
  kpisRefreshError: UiError | null;
  /** points per trend (the "last N queries") */
  n: number;
  saving: Partial<Record<CardId, boolean>>;
  saveError: Partial<Record<CardId, UiError>>;
  reindex: ReindexState;
  loadHyperparams: () => Promise<void>;
  loadKpis: () => Promise<void>;
  setN: (n: number) => void;
  /** PUT a partial update for one card; resolves true when the server accepted it */
  save: (card: CardId, patch: Partial<Record<HpKey, number>>) => Promise<boolean>;
  askReindex: (open: boolean) => void;
  startReindex: () => Promise<void>;
}

let kpiSeq = 0;
const IDLE_REINDEX = (): ReindexState => ({ activity: "idle", steps: initialSteps() });

export const useTelemetryStore = create<TelemetryState>()((set, get) => ({
  hp: { state: "idle" },
  kpis: { state: "idle" },
  kpisAt: null,
  kpisRefreshError: null,
  n: 30,
  saving: {},
  saveError: {},
  reindex: IDLE_REINDEX(),

  loadHyperparams: async () => {
    if (get().hp.state !== "ok") set({ hp: { state: "loading" } });
    try {
      set({ hp: { state: "ok", data: await call<HyperparamsResponse>(() => api.GET("/api/hyperparams")) } });
    } catch (e) {
      set({ hp: { state: "error", error: toUiError(failureFromThrown(e)) } });
    }
  },

  loadKpis: async () => {
    const mine = ++kpiSeq;
    if (get().kpis.state !== "ok") set({ kpis: { state: "loading" } });
    try {
      const data = await call<KpisResponse>(() => api.GET("/api/kpis", { params: { query: { n: get().n } } }));
      if (mine === kpiSeq) set({ kpis: { state: "ok", data }, kpisAt: Date.now(), kpisRefreshError: null });
    } catch (e) {
      if (mine !== kpiSeq) return;
      const error = toUiError(failureFromThrown(e));
      // a failed refresh keeps the last good numbers but says they are stale; a failed first load shows the error
      if (get().kpis.state === "ok") set({ kpisRefreshError: error });
      else set({ kpis: { state: "error", error } });
    }
  },

  setN: (n) => {
    set({ n });
    void get().loadKpis();
  },

  save: async (card, patch) => {
    set((s) => ({ saving: { ...s.saving, [card]: true }, saveError: { ...s.saveError, [card]: undefined } }));
    try {
      const body: Schemas["HyperparamsUpdate"] = patch;
      const data = await call<HyperparamsResponse>(() => api.PUT("/api/hyperparams", { body }));
      set((s) => ({ hp: { state: "ok", data }, saving: { ...s.saving, [card]: false } }));
      return true;
    } catch (e) {
      set((s) => ({ saving: { ...s.saving, [card]: false }, saveError: { ...s.saveError, [card]: toUiError(failureFromThrown(e)) } }));
      return false;
    }
  },

  askReindex: (open) => set((s) => (s.reindex.activity === "running" ? {} : { reindex: { ...IDLE_REINDEX(), activity: open ? "confirm" : "idle" } })),

  startReindex: async () => {
    if (get().reindex.activity === "running") return;
    set({ reindex: { activity: "running", steps: initialSteps() } });
    const patch = (f: (r: ReindexState) => ReindexState) => set((s) => ({ reindex: f(s.reindex) }));
    try {
      const body = await postStream("/api/reindex", {});
      let finished = false;
      for await (const e of parseSse(body)) {
        if (e.event === "step") patch((r) => ({ ...r, steps: applyStepEvent(r.steps, e.data as StepEvent) }));
        else if (e.event === "done") {
          finished = true;
          const d = e.data as NonNullable<ReindexState["result"]>;
          patch((r) => ({ ...r, activity: "done", result: d, steps: r.steps.map((s) => (s.status === "done" ? s : { ...s, status: "done" as const })) }));
        } else if (e.event === "error") {
          finished = true;
          const d = e.data as { code?: string; message?: string };
          patch((r) => ({ ...r, activity: "error", steps: failActiveStep(r.steps), error: { code: d.code ?? "ingest_failed", message: d.message ?? "Re-indexing failed" } }));
        }
      }
      if (!finished) throw new ApiFailure(0, "stream_ended", "The connection closed before re-indexing finished");
    } catch (e) {
      patch((r) => ({ ...r, activity: "error", steps: failActiveStep(r.steps), error: toUiError(failureFromThrown(e)) }));
    }
    // whatever happened, the index and the "re-index required" state may have changed
    void get().loadHyperparams();
    void get().loadKpis();
  },
}));

export function resetTelemetryStoreForTests(): void {
  kpiSeq = 0;
  useTelemetryStore.setState({ hp: { state: "idle" }, kpis: { state: "idle" }, kpisAt: null, kpisRefreshError: null, n: 30, saving: {}, saveError: {}, reindex: IDLE_REINDEX() });
}
