/** Small accessible on/off switch used on nodes and edges (carries `nodrag nopan` so React Flow ignores it). */
export function Switch({ on, label, onChange, disabled, title }: { on: boolean; label: string; onChange: () => void; disabled?: boolean; title?: string }) {
  return (
    <button
      type="button" role="switch" aria-checked={on} aria-label={label} title={title ?? label} disabled={disabled}
      onClick={(e) => { e.stopPropagation(); onChange(); }}
      className={"nodrag nopan relative inline-flex h-4 w-7 shrink-0 items-center rounded-full transition-colors disabled:cursor-not-allowed disabled:opacity-40 " + (on ? "bg-accent-600" : "bg-neutral-400")}
    >
      <span aria-hidden className={"inline-block h-3 w-3 rounded-full bg-white shadow transition-transform " + (on ? "translate-x-3.5" : "translate-x-0.5")} />
    </button>
  );
}
