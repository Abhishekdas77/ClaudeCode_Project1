import { PRACTICE_AREAS } from "../store/useAppStore";
import type { Turn } from "../store/useChatStore";
import { AnswerCard } from "./AnswerCard";

export function TurnView({ turn }: { turn: Turn }) {
  const area = PRACTICE_AREAS.find((a) => a.value === turn.practiceArea)?.label;
  return (
    <section aria-label="Question and answers" className="space-y-3">
      <div className="flex items-start gap-3">
        <span aria-hidden className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-neutral-800 text-xs font-semibold text-white">You</span>
        <div className="min-w-0 rounded-lg bg-neutral-100 px-3.5 py-2 text-sm text-neutral-900">
          <p className="whitespace-pre-wrap break-words">{turn.query}</p>
          <p className="mt-1 text-xs text-neutral-500">{area} guardrails{turn.compare ? " · all 3 engines" : ""}</p>
        </div>
      </div>
      <div className={turn.compare ? "grid gap-4 xl:grid-cols-3" : ""}>
        {turn.runs.map((run) => <AnswerCard key={run.engine} turn={turn} run={run} />)}
      </div>
    </section>
  );
}
