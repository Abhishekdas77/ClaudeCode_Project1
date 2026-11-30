import { create } from "zustand";
import { api, type PracticeArea, type Schemas } from "../api/client";
import type { GraphPayload } from "../api/responses";
import { buildIndex, neighbourhood, toggled, type GraphIndex } from "../graph/model";
import type { GroupBy } from "../graph/sphereLayout";
import { call, failureFromThrown } from "../lib/http";
import { toUiError, type UiError } from "./useIngestStore";

export type AreaFilter = "all" | PracticeArea;
export type Focus = { kind: "node" | "edge"; id: string } | null;
export type SyncState = { state: "idle" } | { state: "saving" } | { state: "saved"; at: number } | { state: "error"; error: UiError };
export type Load = { state: "idle" | "loading" } | { state: "ok"; payload: GraphPayload; index: GraphIndex } | { state: "error"; error: UiError };

/** The view is limited to this many nodes (the API maximum); the highest-degree ones are kept. */
export const NODE_LIMIT = 5000;
const SYNC_DEBOUNCE_MS = 250;

interface GraphState {
  load: Load;
  area: AreaFilter;
  groupBy: GroupBy;
  hops: number;
  query: string;
  autoRotate: boolean;
  /** The selection. Empty = nothing restricted. Mirrors POST /graph/selection (the server holds the same sets). */
  selNodes: Set<string>;
  selEdges: Set<string>;
  applyToRetrieval: boolean;
  focus: Focus;
  sync: SyncState;
  loadGraph: () => Promise<void>;
  setArea: (a: AreaFilter) => void;
  setGroupBy: (g: GroupBy) => void;
  setHops: (k: number) => void;
  setQuery: (q: string) => void;
  setAutoRotate: (on: boolean) => void;
  setFocus: (f: Focus) => void;
  toggleNode: (id: string) => void;
  toggleEdge: (id: string) => void;
  selectAll: () => void;
  clearSelection: () => void;
  selectNeighbourhood: () => void;
  setApplyToRetrieval: (on: boolean) => void;
  retrySync: () => void;
}

let syncTimer: ReturnType<typeof setTimeout> | null = null;
let syncSeq = 0;
let loadSeq = 0;
let adopted = false; // the first successful load adopts the server's selection (it survives reloads)

const reducedMotion = () => typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export const useGraphStore = create<GraphState>()((set, get) => {
  /** Send the current selection to the backend (debounced; only the latest request may report its result). */
  const scheduleSync = () => {
    if (syncTimer) clearTimeout(syncTimer);
    set({ sync: { state: "saving" } });
    syncTimer = setTimeout(async () => {
      syncTimer = null;
      const mine = ++syncSeq;
      const { selNodes, selEdges, applyToRetrieval } = get();
      const body: Schemas["SelectionRequest"] = { node_ids: [...selNodes], edge_ids: [...selEdges], apply_to_retrieval: applyToRetrieval };
      try {
        await call(() => api.POST("/api/graph/selection", { body }));
        if (mine === syncSeq) set({ sync: { state: "saved", at: Date.now() } });
      } catch (e) {
        if (mine === syncSeq) set({ sync: { state: "error", error: toUiError(failureFromThrown(e)) } });
      }
    }, SYNC_DEBOUNCE_MS);
  };
  const select = (selNodes: Set<string>, selEdges: Set<string>) => {
    set({ selNodes, selEdges });
    scheduleSync();
  };

  return {
    load: { state: "idle" },
    area: "all",
    groupBy: "type",
    hops: 2,
    query: "",
    autoRotate: !reducedMotion(),
    selNodes: new Set(),
    selEdges: new Set(),
    applyToRetrieval: true,
    focus: null,
    sync: { state: "idle" },

    loadGraph: async () => {
      const mine = ++loadSeq;
      if (get().load.state !== "ok") set({ load: { state: "loading" } });
      const query: { practice_area?: PracticeArea; limit: number } = { limit: NODE_LIMIT };
      if (get().area !== "all") query.practice_area = get().area as PracticeArea;
      try {
        const payload = await call<GraphPayload>(() => api.GET("/api/graph", { params: { query } }));
        if (mine !== loadSeq) return; // a newer request superseded this one
        const first = !adopted;
        adopted = true;
        const patch: Partial<GraphState> = { load: { state: "ok", payload, index: buildIndex(payload.nodes, payload.links) } };
        if (first) {
          patch.selNodes = new Set(payload.selection.node_ids);
          patch.selEdges = new Set(payload.selection.edge_ids);
          patch.applyToRetrieval = payload.selection.apply_to_retrieval;
        }
        const f = get().focus; // drop a focus that is no longer in the view
        if (f && !(f.kind === "node" ? payload.nodes.some((n) => n.id === f.id) : payload.links.some((l) => l.id === f.id))) patch.focus = null;
        set(patch);
      } catch (e) {
        if (mine === loadSeq) set({ load: { state: "error", error: toUiError(failureFromThrown(e)) } });
      }
    },

    setArea: (area) => {
      set({ area });
      void get().loadGraph();
    },
    setGroupBy: (groupBy) => set({ groupBy }),
    setHops: (hops) => set({ hops: Math.min(6, Math.max(1, Math.round(hops) || 1)) }),
    setQuery: (query) => set({ query }),
    setAutoRotate: (autoRotate) => set({ autoRotate }),
    setFocus: (focus) => set({ focus }),
    toggleNode: (id) => select(toggled(get().selNodes, id), get().selEdges),
    toggleEdge: (id) => select(get().selNodes, toggled(get().selEdges, id)),

    /** Every node in the current view; edges between them become active automatically. */
    selectAll: () => {
      const l = get().load;
      if (l.state === "ok") select(new Set(l.payload.nodes.map((n) => n.id)), new Set());
    },
    clearSelection: () => select(new Set(), new Set()),

    /** Selected nodes (or the focused node when nothing is selected) plus everything within k hops. */
    selectNeighbourhood: () => {
      const { load, selNodes, focus, hops } = get();
      if (load.state !== "ok") return;
      const seeds = selNodes.size ? [...selNodes] : focus?.kind === "node" ? [focus.id] : [];
      if (!seeds.length) return;
      select(neighbourhood(load.index, seeds, hops), new Set()); // relations between them are active without being picked
    },

    setApplyToRetrieval: (applyToRetrieval) => {
      set({ applyToRetrieval });
      scheduleSync();
    },
    retrySync: scheduleSync,
  };
});

/** Test helper: forget what the module remembers between tests. */
export function resetGraphStoreForTests(): void {
  adopted = false;
  loadSeq = syncSeq = 0;
  if (syncTimer) clearTimeout(syncTimer);
  syncTimer = null;
  useGraphStore.setState({ load: { state: "idle" }, selNodes: new Set(), selEdges: new Set(), focus: null, sync: { state: "idle" }, area: "all", query: "" });
}
