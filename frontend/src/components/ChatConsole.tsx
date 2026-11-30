import { useEffect, useRef, useState } from "react";
import { ENGINES, useAppStore } from "../store/useAppStore";
import { ENGINE_ORDER, useChatStore } from "../store/useChatStore";
import { useIngestStore } from "../store/useIngestStore";
import { TurnView } from "./TurnView";

const MAX_QUERY = 4000; // the backend's limit

export function ChatConsole() {
  const { practiceArea, engine } = useAppStore();
  const { turns, busy, ask, stop, clear } = useChatStore();
  const docs = useIngestStore((s) => s.docs);
  const [text, setText] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const engineLabel = ENGINES.find((e) => e.value === engine)?.label;
  const canSend = !busy && text.trim().length > 0 && text.length <= MAX_QUERY;

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [turns.length]);

  const send = (all: boolean) => {
    if (!canSend) return;
    const q = text;
    setText("");
    void ask(q, practiceArea, all ? ENGINE_ORDER : [engine]);
  };
  const noDocs = docs.state === "ok" && docs.data.total_chunks === 0;

  return (
    <section aria-label="Chat console" className="flex min-h-[32rem] flex-col rounded-lg border border-neutral-200 bg-white shadow-sm">
      <header className="flex items-center justify-between border-b border-neutral-200 px-4 py-2.5">
        <h3 className="text-sm font-semibold text-neutral-900">Chat console</h3>
        <button type="button" onClick={clear} disabled={busy || turns.length === 0} className="text-xs font-medium text-neutral-500 hover:text-neutral-900 disabled:opacity-40">Clear</button>
      </header>

      <div className="flex-1 space-y-6 px-4 py-4">
        {turns.length === 0 ? (
          <div className="flex h-full min-h-48 flex-col items-center justify-center text-center">
            <p className="text-sm font-medium text-neutral-800">{noDocs ? "No documents are indexed yet" : "Ask a question about the indexed documents"}</p>
            <p className="mt-1 max-w-md text-sm text-neutral-500">
              {noDocs
                ? "Upload PDF, DOCX or JSON files on the left. Without evidence, answers will state the gap instead of guessing."
                : "Answers cite their sources: click a numbered chip to read the passage, page and section it came from."}
            </p>
          </div>
        ) : (
          turns.map((t) => <TurnView key={t.id} turn={t} />)
        )}
        <div ref={endRef} />
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send(false);
        }}
        className="sticky bottom-0 rounded-b-lg border-t border-neutral-200 bg-white p-3"
      >
        <label htmlFor="chat-input" className="sr-only">Your question</label>
        <textarea
          id="chat-input"
          value={text}
          rows={2}
          maxLength={MAX_QUERY + 200}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send(false);
            }
          }}
          placeholder="Ask a question…  (Enter to send, Shift+Enter for a new line)"
          className="w-full resize-y rounded-md border border-neutral-300 px-3 py-2 text-sm placeholder:text-neutral-400 focus:border-accent-600"
        />
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          <span className={"text-xs " + (text.length > MAX_QUERY ? "font-medium text-red-600" : "text-neutral-400")}>
            {text.length > MAX_QUERY ? `${text.length - MAX_QUERY} characters over the ${MAX_QUERY} limit` : text.length > MAX_QUERY * 0.8 ? `${text.length}/${MAX_QUERY}` : ""}
          </span>
          <div className="flex gap-2">
            {busy && <button type="button" onClick={stop} className="rounded-md border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-700 hover:bg-neutral-50">Stop</button>}
            <button
              type="button"
              disabled={!canSend}
              onClick={() => send(true)}
              title="Runs Standard, HyDE and Graph one after another and shows the answers side by side"
              className="rounded-md border border-accent-600 px-3 py-1.5 text-sm font-medium text-accent-700 hover:bg-accent-50 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Run same question on all 3 engines
            </button>
            <button type="submit" disabled={!canSend} className="rounded-md bg-accent-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-700 disabled:cursor-not-allowed disabled:opacity-40">
              {busy ? "Running…" : `Ask ${engineLabel}`}
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
