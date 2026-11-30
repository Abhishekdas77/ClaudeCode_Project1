import { useEffect } from "react";
import { ChatConsole } from "../components/ChatConsole";
import { DocumentList } from "../components/DocumentList";
import { EngineSelector } from "../components/EngineSelector";
import { PracticeAreaPanel } from "../components/PracticeAreaPanel";
import { SourcePanel } from "../components/SourcePanel";
import { Uploader } from "../components/Uploader";
import { useIngestStore } from "../store/useIngestStore";

/** Tab 1: ingest documents, then question the three engines. State lives in stores, so it survives tab switches. */
export function IngestChatTab() {
  const refresh = useIngestStore((s) => s.refreshDocuments);
  useEffect(() => {
    void refresh();
  }, [refresh]);
  return (
    <div className="grid items-start gap-6 lg:grid-cols-[24rem_minmax(0,1fr)]">
      <div className="space-y-4">
        <Uploader />
        <DocumentList />
      </div>
      <div className="min-w-0 space-y-4">
        <div className="grid gap-4 xl:grid-cols-2">
          <PracticeAreaPanel />
          <EngineSelector />
        </div>
        <ChatConsole />
      </div>
      <SourcePanel />
    </div>
  );
}
