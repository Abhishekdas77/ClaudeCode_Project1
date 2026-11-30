export interface FieldCheck {
  /** the parsed whole number, or null when the text is not valid */
  value: number | null;
  error: string | null;
}

/** Validate the text of an integer field against its range (null bound = unbounded on that side). */
export function checkInteger(raw: string, min: number | null, max: number | null): FieldCheck {
  const text = raw.trim();
  const range = min !== null && max !== null ? `from ${min} to ${max}` : min !== null ? `of ${min} or more` : max !== null ? `up to ${max}` : "";
  if (!/^-?\d+$/.test(text)) return { value: null, error: `Enter a whole number ${range}`.trim() };
  const v = Number(text);
  if ((min !== null && v < min) || (max !== null && v > max)) return { value: null, error: `Must be ${range}` };
  return { value: v, error: null };
}

/** Chunk size and overlap together: the overlap must stay below the size (the backend enforces the same rule). */
export function checkChunking(sizeRaw: string, overlapRaw: string, size: { min: number | null; max: number | null }, overlapMin: number | null): { size: FieldCheck; overlap: FieldCheck } {
  const s = checkInteger(sizeRaw, size.min, size.max);
  const o = checkInteger(overlapRaw, overlapMin, s.value !== null ? s.value - 1 : null);
  if (o.value === null && o.error && s.value !== null && /^-?\d+$/.test(overlapRaw.trim()) && Number(overlapRaw) >= s.value)
    return { size: s, overlap: { value: null, error: `Must be smaller than the chunk size (${s.value})` } };
  return { size: s, overlap: o };
}

export const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));
