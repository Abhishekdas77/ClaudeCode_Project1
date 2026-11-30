import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { Engine, PracticeArea } from "../api/client";

/** The five tabs, in display order. Ids are stable (persisted); labels may change. */
export const TABS = [
  { id: "ingest-chat", label: "Ingestion & Chat" },
  { id: "knowledge-graph", label: "Knowledge Graph" },
  { id: "workflow", label: "Workflow" },
  { id: "telemetry", label: "Hyperparameters & KPIs" },
  { id: "benchmark", label: "Benchmark" },
] as const;
export type TabId = (typeof TABS)[number]["id"];

/** UI labels; values are the backend's identifiers. */
export const PRACTICE_AREAS: { value: PracticeArea; label: string }[] = [
  { value: "tax", label: "Tax" },
  { value: "grc", label: "GRC" },
  { value: "deal", label: "Deals" },
];
export const ENGINES: { value: Engine; label: string }[] = [
  { value: "standard", label: "Standard" },
  { value: "hyde", label: "HyDE" },
  { value: "graph", label: "Graph" },
];

interface AppState {
  practiceArea: PracticeArea;
  engine: Engine;
  activeTab: TabId;
  setPracticeArea: (v: PracticeArea) => void;
  setEngine: (v: Engine) => void;
  setActiveTab: (v: TabId) => void;
}

/** Global UI state shared by every tab. Selections survive a reload (localStorage). */
export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      practiceArea: "tax",
      engine: "graph",
      activeTab: "ingest-chat",
      setPracticeArea: (practiceArea) => set({ practiceArea }),
      setEngine: (engine) => set({ engine }),
      setActiveTab: (activeTab) => set({ activeTab }),
    }),
    {
      name: "multi-rag-ui",
      version: 1,
      // A stale or hand-edited value must never put the app into an unknown state.
      merge: (persisted, current) => {
        const p = (persisted ?? {}) as Partial<AppState>;
        return {
          ...current,
          practiceArea: PRACTICE_AREAS.some((a) => a.value === p.practiceArea) ? p.practiceArea! : current.practiceArea,
          engine: ENGINES.some((e) => e.value === p.engine) ? p.engine! : current.engine,
          activeTab: TABS.some((t) => t.id === p.activeTab) ? p.activeTab! : current.activeTab,
        };
      },
    },
  ),
);
