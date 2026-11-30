import { describe, expect, it } from "vitest";
import { checkFile, formatBytes, MAX_FILE_BYTES } from "./files";

describe("checkFile", () => {
  it.each(["a.pdf", "B.DOCX", "rates.json", "x.y.pdf"])("accepts %s", (name) => {
    expect(checkFile({ name, size: 10 })).toEqual({ ok: true });
  });
  it.each([["notes.txt", "Unsupported"], ["noext", "(none)"], ["sheet.csv", "Unsupported"], ["old.doc", "Unsupported"]])("rejects %s", (name, why) => {
    const r = checkFile({ name, size: 10 });
    expect(r.ok).toBe(false);
    expect(!r.ok && r.reason).toContain(why);
  });
  it("rejects empty and oversized files", () => {
    expect(checkFile({ name: "a.pdf", size: 0 })).toMatchObject({ ok: false });
    expect(checkFile({ name: "a.pdf", size: MAX_FILE_BYTES + 1 })).toMatchObject({ ok: false });
    expect(checkFile({ name: "a.pdf", size: MAX_FILE_BYTES })).toEqual({ ok: true });
  });
  it("formats sizes", () => {
    expect([formatBytes(12), formatBytes(2048), formatBytes(5 * 1024 * 1024)]).toEqual(["12 B", "2.0 KB", "5.0 MB"]);
  });
});
