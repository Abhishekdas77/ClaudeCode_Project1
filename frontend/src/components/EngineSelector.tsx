import { ENGINES, useAppStore } from "../store/useAppStore";

const BLURB: Record<string, string> = {
  standard: "Dense vector search, then synthesis.",
  hyde: "Hypothetical answers are embedded to find passages.",
  graph: "Vector + BM25 + knowledge-graph hops, fused with RRF and reranked.",
};

/** RAG engine selector (radio cards; bound to the global engine). */
export function EngineSelector() {
  const { engine, setEngine } = useAppStore();
  return (
    <fieldset className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <legend className="px-1 text-xs font-semibold uppercase tracking-wide text-neutral-500">RAG engine</legend>
      <div className="mt-1 grid gap-2 sm:grid-cols-3">
        {ENGINES.map((e) => {
          const on = e.value === engine;
          return (
            <label key={e.value} className={"cursor-pointer rounded-md border p-2.5 text-sm transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent-500 " + (on ? "border-accent-600 bg-accent-50" : "border-neutral-200 hover:border-neutral-300")}>
              <input type="radio" name="engine" value={e.value} checked={on} onChange={() => setEngine(e.value)} className="sr-only" />
              <span className="block font-semibold text-neutral-900">{e.label}</span>
              <span className="mt-0.5 block text-xs text-neutral-600">{BLURB[e.value]}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}
