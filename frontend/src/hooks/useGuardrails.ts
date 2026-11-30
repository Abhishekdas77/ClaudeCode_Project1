import { useEffect, useState } from "react";
import { api, type Schemas } from "../api/client";
import { call } from "../lib/http";
import { failureFromThrown } from "../lib/http";
import { toUiError, type UiError } from "../store/useIngestStore";

export type GuardrailArea = Schemas["GuardrailArea"];
type State = { state: "loading" } | { state: "ok"; areas: GuardrailArea[] } | { state: "error"; error: UiError };

/** Guardrail rules come from the backend (the same text that goes into the system prompt). */
export function useGuardrails(): State & { reload: () => void } {
  const [state, setState] = useState<State>({ state: "loading" });
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    let alive = true;
    setState({ state: "loading" });
    call<Schemas["GuardrailsResponse"]>(() => api.GET("/api/guardrails"))
      .then((r) => alive && setState({ state: "ok", areas: r.areas }))
      .catch((e) => alive && setState({ state: "error", error: toUiError(failureFromThrown(e)) }));
    return () => {
      alive = false;
    };
  }, [nonce]);
  return { ...state, reload: () => setNonce((n) => n + 1) };
}
