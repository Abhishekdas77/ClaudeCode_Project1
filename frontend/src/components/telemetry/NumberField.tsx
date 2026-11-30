import { useId } from "react";
import { clamp } from "../../telemetry/validate";

interface Props {
  label: string;
  unit?: string;
  raw: string;
  min: number;
  max: number;
  /** current server value and default, shown as context */
  saved: number;
  def: number;
  error: string | null;
  help?: string;
  onChange: (raw: string) => void;
}

/** A whole-number field: free-typing input plus a slider that stay in sync, with the range and default visible. */
export function NumberField({ label, unit, raw, min, max, saved, def, error, help, onChange }: Props) {
  const id = useId();
  const parsed = /^-?\d+$/.test(raw.trim()) ? Number(raw) : saved;
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="text-sm font-medium text-neutral-800">{label}{unit && <span className="ml-1 font-normal text-neutral-500">({unit})</span>}</label>
        <span className="text-xs text-neutral-500">{saved === def ? "default" : <>default {def}</>}</span>
      </div>
      <div className="mt-1.5 flex items-center gap-3">
        <input id={id} type="text" inputMode="numeric" value={raw} aria-invalid={!!error} aria-describedby={`${id}-msg`} onChange={(e) => onChange(e.target.value)}
          className={"w-24 rounded-md border px-2.5 py-1.5 text-sm tabular-nums focus:border-accent-600 " + (error ? "border-red-500 bg-red-50" : "border-neutral-300")} />
        <input type="range" min={min} max={max} step={1} value={clamp(parsed, min, max)} aria-label={`${label} slider`} onChange={(e) => onChange(e.target.value)} className="h-1.5 flex-1 accent-accent-600" />
      </div>
      <p id={`${id}-msg`} className={"mt-1 text-xs " + (error ? "font-medium text-red-600" : "text-neutral-500")}>{error ?? `${min} to ${max}${help ? ` · ${help}` : ""}`}</p>
    </div>
  );
}
