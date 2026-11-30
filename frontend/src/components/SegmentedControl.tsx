import { useId } from "react";

interface Props<T extends string> {
  label: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}

/** Accessible single-choice control (radio group semantics, arrow-key navigation) for the dark top bar. */
export function SegmentedControl<T extends string>({ label, value, options, onChange }: Props<T>) {
  const id = useId();
  return (
    <div className="flex items-center gap-2">
      <span id={id} className="text-xs font-medium uppercase tracking-wide text-neutral-400">
        {label}
      </span>
      <div role="radiogroup" aria-labelledby={id} className="inline-flex rounded-md bg-neutral-800 p-0.5">
        {options.map((o, i) => {
          const selected = o.value === value;
          return (
            <button
              key={o.value}
              type="button"
              role="radio"
              aria-checked={selected}
              tabIndex={selected ? 0 : -1}
              onClick={() => onChange(o.value)}
              onKeyDown={(e) => {
                const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
                if (!step) return;
                e.preventDefault();
                const next = options[(i + step + options.length) % options.length]!;
                onChange(next.value);
                (e.currentTarget.parentElement?.children[options.indexOf(next)] as HTMLElement | undefined)?.focus();
              }}
              className={
                "rounded px-3 py-1 text-sm font-medium transition-colors " +
                (selected ? "bg-accent-600 text-white shadow-sm" : "text-neutral-300 hover:bg-neutral-700 hover:text-white")
              }
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
