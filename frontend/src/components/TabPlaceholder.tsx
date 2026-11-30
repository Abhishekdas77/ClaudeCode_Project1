import type { ReactNode } from "react";
import { ENGINES, PRACTICE_AREAS, useAppStore } from "../store/useAppStore";

interface Props {
  title: string;
  summary: string;
  /** Backend endpoints this tab will use (documentation only; wiring comes with the real tab). */
  endpoints: string[];
  children?: ReactNode;
}

/** Shared placeholder body: proves the tab can read the global store; replaced tab by tab. */
export function TabPlaceholder({ title, summary, endpoints, children }: Props) {
  const { practiceArea, engine } = useAppStore();
  const area = PRACTICE_AREAS.find((a) => a.value === practiceArea)?.label;
  const eng = ENGINES.find((e) => e.value === engine)?.label;
  return (
    <section className="rounded-lg border border-neutral-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-neutral-900">{title}</h2>
          <p className="mt-1 max-w-2xl text-sm text-neutral-600">{summary}</p>
        </div>
        <dl className="flex gap-2 text-xs">
          <div className="rounded bg-accent-50 px-2.5 py-1 text-accent-700">
            <dt className="inline text-neutral-500">Area: </dt>
            <dd className="inline font-medium">{area}</dd>
          </div>
          <div className="rounded bg-accent-50 px-2.5 py-1 text-accent-700">
            <dt className="inline text-neutral-500">Engine: </dt>
            <dd className="inline font-medium">{eng}</dd>
          </div>
        </dl>
      </div>
      {children}
      <div className="mt-6 rounded-md border border-dashed border-neutral-300 bg-neutral-50 p-4">
        <p className="text-xs font-medium uppercase tracking-wide text-neutral-500">Placeholder · backend endpoints</p>
        <ul className="mt-2 space-y-1 font-mono text-xs text-neutral-700">
          {endpoints.map((e) => (
            <li key={e}>{e}</li>
          ))}
        </ul>
      </div>
    </section>
  );
}
