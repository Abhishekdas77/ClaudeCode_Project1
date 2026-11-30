import { useEffect, useMemo, useState } from "react";
import { EntityPanel } from "../components/EntityPanel";
import { GraphLegend } from "../components/GraphLegend";
import { GraphToolbar } from "../components/GraphToolbar";
import { SourcePanel } from "../components/SourcePanel";
import { SphereGraph, type FlyTo } from "../components/SphereGraph";
import { computeActive, searchNodes } from "../graph/model";
import { useGraphStore } from "../store/useGraphStore";

/** Tab 2: the knowledge graph on a sphere. Clicking toggles selection, and the selection filters Graph RAG retrieval. */
export function KnowledgeGraphTab() {
  const g = useGraphStore();
  const [flyTo, setFlyTo] = useState<FlyTo | null>(null);
  const { load, loadGraph } = g;
  useEffect(() => { void loadGraph(); }, [loadGraph]);

  const index = load.state === "ok" ? load.index : null;
  const active = useMemo(() => (index ? computeActive(index, g.selNodes, g.selEdges) : null), [index, g.selNodes, g.selEdges]);
  const matches = useMemo(() => new Set(index && g.query.trim() ? searchNodes(index.nodes, g.query, 50) : []), [index, g.query]);

  const focusNode = (id: string, fly: boolean) => {
    g.setFocus({ kind: "node", id });
    if (fly) setFlyTo((f) => ({ id, nonce: (f?.nonce ?? 0) + 1 }));
  };
  const onNodeClick = (id: string) => { g.toggleNode(id); g.setFocus({ kind: "node", id }); };
  const onEdgeClick = (id: string) => { g.toggleEdge(id); g.setFocus({ kind: "edge", id }); };

  return (
    <div className="space-y-3">
      {index && active ? <GraphToolbar index={index} active={active} onPick={(id) => focusNode(id, true)} /> : null}

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="relative h-[calc(100vh-16rem)] min-h-[30rem] overflow-hidden rounded-lg border border-neutral-800 bg-[#1a1a19]">
          {index && active && (
            <>
              <SphereGraph index={index} groupBy={g.groupBy} active={active} focus={g.focus} matches={matches} autoRotate={g.autoRotate}
                flyTo={flyTo} onNodeClick={onNodeClick} onEdgeClick={onEdgeClick} />
              <GraphLegend index={index} groupBy={g.groupBy} />
              {/* An overlay, not a row above the canvas: appearing/disappearing must never move the canvas under the cursor. */}
              {active.restricting && (
                <p role="note" className={"absolute left-3 top-3 z-10 flex max-w-[min(34rem,70%)] flex-wrap items-center gap-x-3 gap-y-1 rounded-md border px-3 py-1.5 text-xs shadow-lg " + (g.applyToRetrieval ? "border-accent-600 bg-neutral-900/95 text-neutral-100" : "border-neutral-600 bg-neutral-900/95 text-neutral-300")}>
                  <span>{g.applyToRetrieval ? <><strong className="text-accent-500">Graph RAG is restricted to the selection.</strong> Vector and BM25 search are unaffected.</> : "The selection is only a view: retrieval is not restricted."}</span>
                  <label className="flex items-center gap-1.5 whitespace-nowrap"><input type="checkbox" checked={g.applyToRetrieval} onChange={(e) => g.setApplyToRetrieval(e.target.checked)} /> Apply to retrieval</label>
                </p>
              )}
              {load.state === "ok" && load.payload.truncated && (
                <p role="note" className="absolute right-3 top-3 z-10 rounded bg-amber-100 px-2.5 py-1 text-xs font-medium text-amber-900">Showing the {load.payload.nodes.length.toLocaleString()} highest-degree entities only</p>
              )}
              {index.nodes.length === 0 && (
                <div className="absolute inset-0 z-10 flex flex-col items-center justify-center text-center text-neutral-300">
                  <p className="text-base font-medium">{g.area === "all" ? "The knowledge graph is empty" : "No entities in this practice area"}</p>
                  <p className="mt-1 max-w-sm text-sm text-neutral-400">{g.area === "all" ? "Ingest documents in the Ingestion & Chat tab to build it." : "Choose another practice area or All areas."}</p>
                </div>
              )}
            </>
          )}
          {(load.state === "idle" || load.state === "loading") && (
            <div role="status" className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-neutral-300">
              <span aria-hidden className="h-8 w-8 animate-spin rounded-full border-2 border-neutral-600 border-t-accent-500" />
              <p className="text-sm">Loading the knowledge graph…</p>
            </div>
          )}
          {load.state === "error" && (
            <div role="alert" className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center text-neutral-200">
              <p className="text-base font-medium">Could not load the graph</p>
              <p className="mt-1 text-sm text-neutral-400">{load.error.message}</p>
              {load.error.hint && <p className="mt-0.5 text-sm text-neutral-400">{load.error.hint}</p>}
              <button type="button" onClick={() => void loadGraph()} className="mt-3 rounded-md bg-accent-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-accent-700">Retry</button>
            </div>
          )}
        </div>
        {index ? <EntityPanel index={index} onFocusNode={focusNode} /> : <div className="hidden lg:block" />}
      </div>
      <SourcePanel />
    </div>
  );
}
