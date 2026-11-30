export const ACCEPTED_EXTENSIONS = [".pdf", ".docx", ".json"] as const;
export const MAX_FILE_BYTES = 50 * 1024 * 1024; // the server's default upload limit

export type FileCheck = { ok: true } | { ok: false; reason: string };

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** Client-side pre-check so obvious mistakes never leave the browser (the server validates again). */
export function checkFile(f: { name: string; size: number }): FileCheck {
  const ext = f.name.slice(f.name.lastIndexOf(".")).toLowerCase();
  if (!f.name.includes(".") || !(ACCEPTED_EXTENSIONS as readonly string[]).includes(ext))
    return { ok: false, reason: `Unsupported type "${f.name.includes(".") ? ext : "(none)"}" — use PDF, DOCX or JSON` };
  if (f.size === 0) return { ok: false, reason: "The file is empty" };
  if (f.size > MAX_FILE_BYTES) return { ok: false, reason: `Larger than ${formatBytes(MAX_FILE_BYTES)}` };
  return { ok: true };
}
