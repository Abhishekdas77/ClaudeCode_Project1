import { useGuardrails } from "../hooks/useGuardrails";
import type { PracticeArea } from "../api/client";
import { PRACTICE_AREAS, useAppStore } from "../store/useAppStore";

/** Dropdown (bound to the global practice area) + the guardrail rules that apply to every answer. */
export function PracticeAreaPanel() {
  const { practiceArea, setPracticeArea } = useAppStore();
  const g = useGuardrails();
  const active = g.state === "ok" ? g.areas.find((a) => a.id === practiceArea) : undefined;
  return (
    <section aria-label="Practice area" className="rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <label htmlFor="practice-area" className="text-xs font-semibold uppercase tracking-wide text-neutral-500">Practice area</label>
      <select
        id="practice-area"
        value={practiceArea}
        onChange={(e) => setPracticeArea(e.target.value as PracticeArea)}
        className="mt-1.5 block w-full rounded-md border border-neutral-300 bg-white px-3 py-2 text-sm font-medium text-neutral-900 focus:border-accent-600"
      >
        {PRACTICE_AREAS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
      </select>

      <div className="mt-3 rounded-md bg-neutral-50 p-3" aria-live="polite">
        {g.state === "loading" && <div role="status" aria-label="Loading guardrails" className="animate-pulse space-y-2"><div className="h-3 w-2/3 rounded bg-neutral-200" /><div className="h-3 w-5/6 rounded bg-neutral-200" /></div>}
        {g.state === "error" && (
          <div role="alert" className="text-sm text-red-700">
            <p>Could not load the guardrail rules: {g.error.message}</p>
            <button type="button" onClick={g.reload} className="mt-1 text-xs font-medium underline">Retry</button>
          </div>
        )}
        {active && (
          <>
            <p className="text-sm font-semibold text-neutral-900">{active.name}</p>
            <ul className="mt-1.5 list-disc space-y-1 pl-5 text-sm text-neutral-700">{active.rules.map((r) => <li key={r}>{r}</li>)}</ul>
            <p className="mt-2 text-xs text-neutral-500">Active guardrails: added to the system prompt of every engine.</p>
          </>
        )}
      </div>
    </section>
  );
}
