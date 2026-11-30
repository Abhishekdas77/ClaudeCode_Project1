import { useCallback, useEffect, useState } from "react";
import { api, type Schemas } from "../api/client";
import { call, failureFromThrown } from "../lib/http";
import type { Focus } from "../store/useGraphStore";
import { toUiError, type UiError } from "../store/useIngestStore";

export type NodeDetail = Schemas["NodeDetail"];
export type EdgeDetail = Schemas["EdgeDetail"];
export type Detail = { kind: "node"; data: NodeDetail } | { kind: "edge"; data: EdgeDetail };
type State = { state: "idle" } | { state: "loading" } | { state: "ok"; detail: Detail } | { state: "error"; error: UiError };

const cache = new Map<string, Detail>();
/** Forget cached details (they change when documents are re-ingested). */
export const clearEntityDetailCache = () => cache.clear();

/** Fetch details of the focused node/edge (cached; the latest focus always wins). */
export function useEntityDetail(focus: Focus): State & { retry: () => void } {
  const [state, setState] = useState<State>({ state: "idle" });
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    if (!focus) return setState({ state: "idle" });
    const key = `${focus.kind}:${focus.id}`;
    const hit = cache.get(key);
    if (hit) return setState({ state: "ok", detail: hit });
    let alive = true;
    setState({ state: "loading" });
    const run = focus.kind === "node"
      ? call<NodeDetail>(() => api.GET("/api/graph/nodes/{node_id}", { params: { path: { node_id: focus.id } } })).then((data): Detail => ({ kind: "node", data }))
      : call<EdgeDetail>(() => api.GET("/api/graph/edges/{edge_id}", { params: { path: { edge_id: focus.id } } })).then((data): Detail => ({ kind: "edge", data }));
    run
      .then((detail) => { cache.set(key, detail); if (alive) setState({ state: "ok", detail }); })
      .catch((e) => alive && setState({ state: "error", error: toUiError(failureFromThrown(e)) }));
    return () => { alive = false; };
  }, [focus?.kind, focus?.id, nonce]); // eslint-disable-line react-hooks/exhaustive-deps
  return { ...state, retry: useCallback(() => setNonce((n) => n + 1), []) };
}
