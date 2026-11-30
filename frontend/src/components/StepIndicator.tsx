import { STEP_DEFS, stepCaption, type StepState } from "../store/ingestReducer";

const BAR: Record<StepState["status"], string> = {
  pending: "bg-neutral-200",
  running: "bg-accent-500 animate-pulse",
  done: "bg-accent-600",
  error: "bg-red-500",
};

/** The six pipeline steps of one file. Status is never colour-only: each step also has a text caption. */
export function StepIndicator({ steps }: { steps: StepState[] }) {
  return (
    <ol className="grid grid-cols-6 gap-1" aria-label="Ingestion steps">
      {STEP_DEFS.map((d, i) => {
        const s = steps[i]!;
        const caption = stepCaption(s);
        return (
          <li key={d.key} title={`${d.n}. ${d.label}: ${caption}`} aria-label={`Step ${d.n}, ${d.label}: ${caption}`}>
            <div className={`h-1.5 rounded-full ${BAR[s.status]}`} />
            <p className={"mt-1 whitespace-nowrap text-[10px] leading-tight tracking-tight " + (s.status === "error" ? "font-semibold text-red-600" : s.status === "pending" ? "text-neutral-400" : "text-neutral-700")}>{d.short}</p>
            <p aria-hidden className={"whitespace-nowrap text-[10px] leading-tight tabular-nums " + (s.status === "error" ? "text-red-600" : s.status === "done" ? "text-emerald-600" : "text-neutral-400")}>
              {s.status === "done" ? "✓" : s.status === "error" ? "✕" : s.status === "running" ? caption : "·"}
            </p>
          </li>
        );
      })}
    </ol>
  );
}
