import { describeSource } from "../lib/citations";
import type { Citation } from "../api/responses";

interface Props {
  citation: Citation;
  label: string;
  active: boolean;
  onOpen: (c: Citation) => void;
}

/** Inline numbered chip; opens the source side panel. */
export function CitationChip({ citation, label, active, onOpen }: Props) {
  const where = describeSource(citation);
  return (
    <button
      type="button"
      onClick={() => onOpen(citation)}
      aria-pressed={active}
      aria-label={`Source ${label}: ${where}`}
      title={where}
      className={
        "mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded px-1 align-baseline text-xs font-semibold ring-1 transition-colors " +
        (active ? "bg-accent-600 text-white ring-accent-600" : "bg-accent-50 text-accent-700 ring-accent-100 hover:bg-accent-100")
      }
    >
      {label}
    </button>
  );
}
