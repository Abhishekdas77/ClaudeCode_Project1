import { create } from "zustand";
import { api, type Engine, type PracticeArea, type Schemas } from "../api/client";
import type { ChatResult, NodeEvent } from "../api/responses";
import { ApiFailure, call, failureFromThrown, postStream } from "../lib/http";
import { parseSse } from "../lib/sse";
import { applyNodeEvent, type NodeProgress } from "./chatReducer";
import { toUiError, type UiError } from "./useIngestStore";

export type RunStatus = "queued" | "running" | "done" | "error" | "cancelled";
export interface EngineRun {
  engine: Engine;
  status: RunStatus;
  nodes: NodeProgress[];
  result?: ChatResult;
  error?: UiError;
}
export interface Turn {
  id: string;
  query: string;
  practiceArea: PracticeArea;
  /** true for "run on all 3 engines" (rendered side by side). */
  compare: boolean;
  runs: EngineRun[];
}
/** Generated from the backend schema (GET /api/chunks/{chunk_id}). */
export type ChunkDetail = Schemas["ChunkDetail"];
export type ChunkState = { state: "loading" } | { state: "ok"; chunk: ChunkDetail } | { state: "error"; error: UiError };

export interface OpenCitation {
  chunkId: string;
  /** What the answer said about it (shown even while / if the full chunk fails to load). */
  doc: string;
  page: number | null;
  section: string | null;
  tag: string;
}

interface ChatState {
  turns: Turn[];
  busy: boolean;
  open: OpenCitation | null;
  chunks: Record<string, ChunkState>;
  ask: (query: string, practiceArea: PracticeArea, engines: Engine[]) => Promise<void>;
  retry: (turnId: string, engine: Engine) => Promise<void>;
  stop: () => void;
  clear: () => void;
  openCitation: (c: OpenCitation) => void;
  closeCitation: () => void;
}

let controller: AbortController | null = null;
let seq = 0;

export const ENGINE_ORDER: Engine[] = ["standard", "hyde", "graph"];

export const useChatStore = create<ChatState>()((set, get) => {
  const patchRun = (turnId: string, engine: Engine, p: Partial<EngineRun> | ((r: EngineRun) => Partial<EngineRun>)) =>
    set((s) => ({
      turns: s.turns.map((t) =>
        t.id !== turnId ? t : { ...t, runs: t.runs.map((r) => (r.engine !== engine ? r : { ...r, ...(typeof p === "function" ? p(r) : p) })) },
      ),
    }));

  async function runEngine(turn: Turn, engine: Engine, signal: AbortSignal): Promise<void> {
    patchRun(turn.id, engine, { status: "running", nodes: [], error: undefined, result: undefined });
    try {
      const body: Schemas["ChatRequest"] = { query: turn.query, practice_area: turn.practiceArea, engine };
      const stream = await postStream("/api/chat/stream", { body: JSON.stringify(body), headers: { "content-type": "application/json" }, signal });
      let finished = false;
      for await (const e of parseSse(stream)) {
        if (e.event === "node") patchRun(turn.id, engine, (r) => ({ nodes: applyNodeEvent(r.nodes, e.data as NodeEvent) }));
        else if (e.event === "result") patchRun(turn.id, engine, { status: "done", result: e.data as ChatResult });
        else if (e.event === "done") finished = true;
        else if (e.event === "error") {
          const err = e.data as { code?: string; message?: string };
          throw new ApiFailure(0, err.code ?? "engine_failed", err.message ?? "The engine failed");
        }
      }
      if (!finished && get().turns.find((t) => t.id === turn.id)?.runs.find((r) => r.engine === engine)?.status !== "done")
        throw new ApiFailure(0, "stream_ended", "The connection closed before an answer arrived");
    } catch (e) {
      const f = failureFromThrown(e);
      if (f.code === "aborted") patchRun(turn.id, engine, { status: "cancelled" });
      else patchRun(turn.id, engine, { status: "error", error: toUiError(f) });
    }
  }

  /** Engines run one after another so each one's timings are measured without the others competing for the CPU. */
  async function runTurn(turn: Turn, engines: Engine[]): Promise<void> {
    controller = new AbortController();
    const { signal } = controller;
    set({ busy: true });
    try {
      for (const engine of engines) {
        if (signal.aborted) patchRun(turn.id, engine, { status: "cancelled" });
        else await runEngine(turn, engine, signal);
      }
    } finally {
      controller = null;
      set({ busy: false });
    }
  }

  return {
    turns: [],
    busy: false,
    open: null,
    chunks: {},

    ask: async (query, practiceArea, engines) => {
      if (get().busy || !query.trim() || !engines.length) return;
      const turn: Turn = {
        id: `t${++seq}`,
        query: query.trim(),
        practiceArea,
        compare: engines.length > 1,
        runs: engines.map((engine) => ({ engine, status: "queued", nodes: [] })),
      };
      set((s) => ({ turns: [...s.turns, turn] }));
      await runTurn(turn, engines);
    },

    retry: async (turnId, engine) => {
      const turn = get().turns.find((t) => t.id === turnId);
      if (!turn || get().busy) return;
      await runTurn(turn, [engine]);
    },

    stop: () => controller?.abort(),
    clear: () => set({ turns: [], open: null }),
    closeCitation: () => set({ open: null }),

    openCitation: (c) => {
      set({ open: c });
      const have = get().chunks[c.chunkId];
      if (have && have.state !== "error") return;
      set((s) => ({ chunks: { ...s.chunks, [c.chunkId]: { state: "loading" } } }));
      call<ChunkDetail>(() => api.GET("/api/chunks/{chunk_id}", { params: { path: { chunk_id: c.chunkId } } }))
        .then((chunk) => set((s) => ({ chunks: { ...s.chunks, [c.chunkId]: { state: "ok", chunk } } })))
        .catch((e) => set((s) => ({ chunks: { ...s.chunks, [c.chunkId]: { state: "error", error: toUiError(failureFromThrown(e)) } } })));
    },
  };
});
