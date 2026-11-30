import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Health } from "../api/responses";

type State = { kind: "checking" } | { kind: "down" } | { kind: "up"; health: Health };

/** Polls GET /api/health. Makes an unreachable backend or an offline stand-in LLM visible in the shell. */
export function ApiStatus() {
  const [state, setState] = useState<State>({ kind: "checking" });

  useEffect(() => {
    let alive = true;
    const check = async () => {
      const { data, error } = await api.GET("/api/health").catch(() => ({ data: undefined, error: true }));
      if (alive) setState(error || !data ? { kind: "down" } : { kind: "up", health: data as Health });
    };
    void check();
    const t = setInterval(check, 15_000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const { dot, text, title } =
    state.kind === "checking"
      ? { dot: "bg-neutral-500", text: "Checking API…", title: "Contacting the backend" }
      : state.kind === "down"
        ? { dot: "bg-red-500", text: "API unreachable", title: "Start it with: python -m app.cli serve" }
        : !state.health.llm_configured
          ? { dot: "bg-amber-400", text: "API up · no LLM", title: "Chat and benchmark return 503 until an LLM is configured" }
          : state.health.offline_llm
            ? { dot: "bg-amber-400", text: "API up · offline LLM", title: "Answers come from an extractive stand-in, not an LLM" }
            : { dot: "bg-emerald-500", text: "API connected", title: `Backend v${state.health.version}` };

  return (
    <div role="status" title={title} className="flex items-center gap-2 text-xs text-neutral-300">
      <span aria-hidden className={`h-2 w-2 rounded-full ${dot}`} />
      {text}
    </div>
  );
}
