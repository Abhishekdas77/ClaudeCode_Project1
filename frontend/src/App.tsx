import { Suspense, lazy } from "react";
import { TabNav, panelId, tabId } from "./components/TabNav";
import { TopBar } from "./components/TopBar";
import { IngestChatTab } from "./tabs/IngestChatTab";
import { TelemetryTab } from "./tabs/TelemetryTab";
import { useAppStore, type TabId } from "./store/useAppStore";

// three.js + the graph library are ~1.9 MB: load them only when the Knowledge Graph tab is opened.
const KnowledgeGraphTab = lazy(() => import("./tabs/KnowledgeGraphTab").then((m) => ({ default: m.KnowledgeGraphTab })));

const WorkflowTab = lazy(() => import("./tabs/WorkflowTab").then((m) => ({ default: m.WorkflowTab })));

const BenchmarkTab = lazy(() => import("./tabs/BenchmarkTab").then((m) => ({ default: m.BenchmarkTab })));

const PANELS: Record<TabId, React.ComponentType> = {
  "ingest-chat": IngestChatTab,
  "knowledge-graph": KnowledgeGraphTab,
  workflow: WorkflowTab,
  telemetry: TelemetryTab,
  benchmark: BenchmarkTab,
};

export default function App() {
  const activeTab = useAppStore((s) => s.activeTab);
  const Panel = PANELS[activeTab];
  return (
    <div className="flex min-h-full flex-col">
      <div className="print:hidden"><TopBar /></div>
      <div className="print:hidden"><TabNav /></div>
      <main
        id={panelId(activeTab)}
        role="tabpanel"
        aria-labelledby={tabId(activeTab)}
        tabIndex={0}
        className="mx-auto w-full max-w-screen-2xl flex-1 px-6 py-6"
      >
        <Suspense fallback={<p role="status" className="py-16 text-center text-sm text-neutral-500">Loading…</p>}>
          <Panel />
        </Suspense>
      </main>
    </div>
  );
}
