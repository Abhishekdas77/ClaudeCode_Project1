import { create } from "zustand";
import { api, type Engine, type PracticeArea, type Schemas } from "../api/client";
import type { ChatResult, CompareDone, CompareRow, EngineTopology, GoldQuestionRef, NodeRunEvent, WorkflowResponse } from "../api/responses";
import { call, failureFromThrown, postStream } from "../lib/http";
import { parseSse } from "../lib/sse";
import { applyRunEvent, emptyTrace, type RunTrace } from "../workflow/runState";
import { toUiError, type UiError } from "./useIngestStore";

export type Load = { state: "idle" | "loading" } | { state: "ok"; engines: Partial<Record<Engine, EngineTopology>> } | { state: "error"; error: UiError };
export type Activity = "idle" | "running" | "done" | "error" | "cancelled";
export type Phase = "current" | "all_on";
type Toggles = { nodes: Record<string, boolean>; edges: Record<string, boolean> };

interface WorkflowState {
  load: Load;
  toggles: Toggles;
  toggleError: UiError | null;
  /** live execution (single run or compare phase): what each node did and which edges carried data */
  trace: RunTrace;
  query: string;
  gold: { state: "idle" | "loading" | "ok" | "unavailable" | "error"; questions: GoldQuestionRef[] };
  score: boolean;
  /** node ids whose I/O preview is open */
  expanded: Record<string, boolean>;
  run: { activity: Activity; engine?: Engine; result?: ChatResult; error?: UiError };
  compare: { activity: Activity; phase: Phase | null; of: number; rows: Partial<Record<Phase, CompareRow>>; done?: CompareDone; error?: UiError };
  loadWorkflow: () => Promise<void>;
  loadGold: () => Promise<void>;
  setQuery: (q: string) => void;
  setScore: (v: boolean) => void;
  toggleNode: (id: string) => void;
  toggleEdge: (id: string) => void;
  resetToggles: () => void;
  toggleExpanded: (id: string, open?: boolean) => void;
  runQuery: (engine: Engine, practiceArea: PracticeArea) => Promise<void>;
  compareVariations: (engine: Engine, practiceArea: PracticeArea) => Promise<void>;
  stop: () => void;
}

let controller: AbortController | null = null;
let toggleChain: Promise<void> = Promise.resolve();

/** The gold question whose text is exactly the query (so the comparison can score recall), if any. */
export const goldFor = (query: string, questions: readonly GoldQuestionRef[]) => questions.find((q) => q.question === query.trim());

export const useWorkflowStore = create<WorkflowState>()((set, get) => {
  const topology = (engine?: Engine): EngineTopology | undefined => {
    const l = get().load;
    return l.state === "ok" ? l.engines[engine ?? "graph"] : undefined;
  };

  /** Optimistic toggle; requests are serialised so the server ends in the order the user clicked. */
  const sendToggle = (apply: (t: Toggles) => Toggles, body: Schemas["ToggleRequest"]) => {
    const before = get().toggles;
    set({ toggles: apply(before), toggleError: null });
    toggleChain = toggleChain.then(async () => {
      try {
        const server = await call<Toggles>(() => api.POST("/api/workflow/toggle", { body }));
        set({ toggles: { nodes: server.nodes, edges: server.edges } });
      } catch (e) {
        set({ toggles: before, toggleError: toUiError(failureFromThrown(e)) }); // roll back: the UI must show what the server really has
      }
    });
  };

  async function stream(path: string, body: unknown, onEvent: (event: string, data: unknown) => void): Promise<void> {
    controller = new AbortController();
    const res = await postStream(path, { body: JSON.stringify(body), headers: { "content-type": "application/json" }, signal: controller.signal });
    for await (const e of parseSse(res)) onEvent(e.event, e.data);
  }

  return {
    load: { state: "idle" },
    toggles: { nodes: {}, edges: {} },
    toggleError: null,
    trace: emptyTrace(),
    query: "",
    gold: { state: "idle", questions: [] },
    score: false,
    expanded: {},
    run: { activity: "idle" },
    compare: { activity: "idle", phase: null, of: 0, rows: {} },

    loadWorkflow: async () => {
      if (get().load.state !== "ok") set({ load: { state: "loading" } });
      try {
        const w = await call<WorkflowResponse>(() => api.GET("/api/workflow"));
        set({ load: { state: "ok", engines: w.engines }, toggles: { nodes: w.toggles.nodes, edges: w.toggles.edges } });
      } catch (e) {
        set({ load: { state: "error", error: toUiError(failureFromThrown(e)) } });
      }
    },

    loadGold: async () => {
      if (get().gold.state === "ok" || get().gold.state === "loading") return;
      set({ gold: { state: "loading", questions: [] } });
      try {
        const g = await call<{ available: boolean; questions: GoldQuestionRef[] }>(() => api.GET("/api/eval/questions"));
        set({ gold: { state: g.available ? "ok" : "unavailable", questions: g.questions } });
      } catch {
        set({ gold: { state: "error", questions: [] } });
      }
    },

    setQuery: (query) => set({ query }),
    setScore: (score) => set({ score }),

    toggleNode: (id) => {
      const enabled = !(get().toggles.nodes[id] ?? true);
      sendToggle((t) => ({ ...t, nodes: { ...t.nodes, [id]: enabled } }), { node: id, enabled });
    },
    toggleEdge: (id) => {
      const l = get().load;
      const edge = l.state === "ok" ? Object.values(l.engines).flatMap((t) => t?.edges ?? []).find((e) => e.id === id) : undefined;
      if (edge && !edge.toggleable) {
        set({ toggleError: { code: "edge_not_toggleable", message: `The relation ${id} cannot be cut`, hint: "Switch off one of its nodes instead." } });
        return;
      }
      const enabled = !(get().toggles.edges[id] ?? true);
      sendToggle((t) => ({ ...t, edges: { ...t.edges, [id]: enabled } }), { edge: id, enabled });
    },
    resetToggles: () => sendToggle(() => ({ nodes: {}, edges: {} }), { reset: true }),
    toggleExpanded: (id, open) => set((s) => ({ expanded: { ...s.expanded, [id]: open ?? !s.expanded[id] } })),

    runQuery: async (engine, practiceArea) => {
      const { query } = get();
      if (!query.trim() || get().run.activity === "running" || get().compare.activity === "running") return;
      const edges = topology(engine)?.edges ?? [];
      set({ trace: emptyTrace(), run: { activity: "running", engine } });
      try {
        await stream("/api/chat/stream", { query: query.trim(), practice_area: practiceArea, engine }, (event, data) => {
          if (event === "node") set((s) => ({ trace: applyRunEvent(s.trace, data as NodeRunEvent, edges) }));
          else if (event === "result") set((s) => ({ run: { ...s.run, result: data as ChatResult } }));
          else if (event === "error") {
            const d = data as { code?: string; message?: string };
            set((s) => ({ run: { ...s.run, activity: "error", error: { code: d.code ?? "engine_failed", message: d.message ?? "The run failed" } } }));
          }
        });
        set((s) => ({ run: s.run.activity === "error" ? s.run : { ...s.run, activity: s.run.result ? "done" : "error", error: s.run.result ? undefined : { code: "stream_ended", message: "The connection closed before an answer arrived" } } }));
      } catch (e) {
        const f = failureFromThrown(e);
        set((s) => ({ run: f.code === "aborted" ? { ...s.run, activity: "cancelled" } : { ...s.run, activity: "error", error: toUiError(f) } }));
      }
    },

    compareVariations: async (engine, practiceArea) => {
      const { query, gold, score } = get();
      if (!query.trim() || get().run.activity === "running" || get().compare.activity === "running") return;
      const q = goldFor(query, gold.questions);
      const edges = topology(engine)?.edges ?? [];
      set({ trace: emptyTrace(), compare: { activity: "running", phase: null, of: 0, rows: {} } });
      const body = { ...(q ? { qid: q.qid } : { query: query.trim() }), engine, practice_area: practiceArea, score };
      try {
        await stream("/api/workflow/compare", body, (event, data) => {
          if (event === "phase") {
            const d = data as { name: Phase; of: number };
            set((s) => ({ trace: emptyTrace(), compare: { ...s.compare, phase: d.name, of: d.of } }));
          } else if (event === "node") set((s) => ({ trace: applyRunEvent(s.trace, data as NodeRunEvent, edges) }));
          else if (event === "result") set((s) => ({ compare: { ...s.compare, rows: { ...s.compare.rows, [(data as CompareRow).phase]: data as CompareRow } } }));
          else if (event === "done") set((s) => ({ compare: { ...s.compare, activity: "done", done: data as CompareDone } }));
          else if (event === "error") {
            const d = data as { code?: string; message?: string };
            set((s) => ({ compare: { ...s.compare, activity: "error", error: { code: d.code ?? "compare_failed", message: d.message ?? "The comparison failed" } } }));
          }
        });
        set((s) => (s.compare.activity === "running" ? { compare: { ...s.compare, activity: "error", error: { code: "stream_ended", message: "The connection closed before the comparison finished" } } } : {}));
      } catch (e) {
        const f = failureFromThrown(e);
        set((s) => ({ compare: f.code === "aborted" ? { ...s.compare, activity: "cancelled" } : { ...s.compare, activity: "error", error: toUiError(f) } }));
      }
    },

    stop: () => controller?.abort(),
  };
});

export function resetWorkflowStoreForTests(): void {
  toggleChain = Promise.resolve();
  controller = null;
  useWorkflowStore.setState({ load: { state: "idle" }, toggles: { nodes: {}, edges: {} }, toggleError: null, trace: emptyTrace(), query: "", score: false,
    gold: { state: "idle", questions: [] }, expanded: {}, run: { activity: "idle" }, compare: { activity: "idle", phase: null, of: 0, rows: {} } });
}
