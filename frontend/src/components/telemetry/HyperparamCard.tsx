import { useEffect, useState, type ReactNode } from "react";
import type { HpKey, HyperparamsResponse } from "../../api/responses";
import { describeFailure, useTelemetryStore, type CardId } from "../../store/useTelemetryStore";
import { checkChunking, checkInteger } from "../../telemetry/validate";
import { NumberField } from "./NumberField";

export interface FieldDef {
  key: HpKey;
  label: string;
  unit?: string;
  help?: string;
}
interface Props {
  id: CardId;
  title: string;
  summary: string;
  fields: FieldDef[];
  hp: HyperparamsResponse;
  /** what saving this card means for the user ("applies from the next question" / "re-index to apply") */
  effect: string;
  children?: ReactNode;
}

/** One hyperparameter card: staged edits with validation, Apply, and Reset to default (which saves). */
export function HyperparamCard({ id, title, summary, fields, hp, effect, children }: Props) {
  const save = useTelemetryStore((s) => s.save);
  const saving = !!useTelemetryStore((s) => s.saving[id]);
  const serverErr = useTelemetryStore((s) => s.saveError[id]);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [justSaved, setJustSaved] = useState(false);
  const serverKey = fields.map((f) => hp[f.key]).join("/");
  useEffect(() => setDraft(Object.fromEntries(fields.map((f) => [f.key, String(hp[f.key])]))), [serverKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const raw = (k: HpKey) => draft[k] ?? String(hp[k]);
  const checks = (() => {
    if (id === "chunking") {
      const c = checkChunking(raw("chunk_size"), raw("chunk_overlap"), hp.ranges.chunk_size, hp.ranges.chunk_overlap.min);
      return { chunk_size: c.size, chunk_overlap: c.overlap } as Record<string, ReturnType<typeof checkInteger>>;
    }
    return Object.fromEntries(fields.map((f) => [f.key, checkInteger(raw(f.key), hp.ranges[f.key].min, hp.ranges[f.key].max)]));
  })();
  const valid = fields.every((f) => checks[f.key]!.value !== null);
  const changed = fields.filter((f) => checks[f.key]!.value !== null && checks[f.key]!.value !== hp[f.key]);
  const dirty = fields.some((f) => raw(f.key).trim() !== String(hp[f.key]));
  const atDefault = fields.every((f) => hp[f.key] === hp.defaults[f.key]);
  const draftIsDefault = fields.every((f) => raw(f.key).trim() === String(hp.defaults[f.key]));

  const apply = async () => {
    setJustSaved(false);
    const ok = await save(id, Object.fromEntries(changed.map((f) => [f.key, checks[f.key]!.value!])));
    setJustSaved(ok);
  };
  const reset = async () => {
    setJustSaved(false);
    setDraft(Object.fromEntries(fields.map((f) => [f.key, String(hp.defaults[f.key])])));
    if (atDefault) return;
    setJustSaved(await save(id, Object.fromEntries(fields.map((f) => [f.key, hp.defaults[f.key]]))));
  };

  return (
    <section aria-label={title} className="flex flex-col rounded-lg border border-neutral-200 bg-white p-4 shadow-sm">
      <div className="flex items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-neutral-900">{title}</h3>
        <span className={"shrink-0 rounded-full px-2 py-0.5 text-xs font-medium " + (atDefault ? "bg-neutral-100 text-neutral-600" : "bg-accent-50 text-accent-700")}>{atDefault ? "default" : "modified"}</span>
      </div>
      <p className="mt-1 text-xs text-neutral-600">{summary}</p>
      <div className="mt-4 space-y-4">
        {fields.map((f) => {
          const dynMax = f.key === "chunk_overlap" ? Math.max((checks.chunk_size?.value ?? hp.chunk_size) - 1, 0) : (hp.ranges[f.key].max ?? 4096);
          return <NumberField key={f.key} label={f.label} unit={f.unit} help={f.help} raw={raw(f.key)} min={hp.ranges[f.key].min ?? 0} max={dynMax} saved={hp[f.key]} def={hp.defaults[f.key]}
            error={checks[f.key]!.error} onChange={(v) => { setJustSaved(false); setDraft((d) => ({ ...d, [f.key]: v })); }} />;
        })}
      </div>
      {children}
      <div className="mt-auto pt-4">
        {serverErr && <p role="alert" className="mb-2 rounded border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs text-red-800"><strong>Not saved:</strong> {describeFailure(serverErr)}{serverErr.hint ? ` ${serverErr.hint}` : ""}</p>}
        {justSaved && !dirty && !serverErr && <p role="status" className="mb-2 text-xs font-medium text-emerald-700">Saved. {effect}</p>}
        <div className="flex items-center justify-between gap-2">
          <button type="button" onClick={() => void reset()} disabled={saving || (atDefault && draftIsDefault)} className="rounded-md border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-700 hover:bg-neutral-50 disabled:cursor-not-allowed disabled:opacity-40">Reset to default</button>
          <button type="button" onClick={() => void apply()} disabled={saving || !valid || changed.length === 0} className="rounded-md bg-accent-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-700 disabled:cursor-not-allowed disabled:opacity-40">{saving ? "Saving…" : "Apply"}</button>
        </div>
      </div>
    </section>
  );
}
