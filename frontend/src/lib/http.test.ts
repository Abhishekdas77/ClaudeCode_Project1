import { describe, expect, it } from "vitest";
import { ApiFailure, call, failureFromBody, failureFromThrown, hintFor } from "./http";

describe("http failures", () => {
  it("reads the backend's structured error body", () => {
    const f = failureFromBody(503, { error: { code: "llm_not_configured", message: "No LLM", details: null, request_id: "abc" } });
    expect([f.status, f.code, f.message, f.requestId]).toEqual([503, "llm_not_configured", "No LLM", "abc"]);
    expect(hintFor(f)).toContain("still work");
    expect(f.message).toBe("No LLM"); // the server's own message is shown as-is, the hint adds something new
  });
  it("falls back for non-structured bodies", () => {
    expect(failureFromBody(404, "<html>")).toMatchObject({ status: 404, code: "http_404" });
    expect(failureFromBody(500, null).message).toContain("500");
  });
  it("treats a proxy's bare 502/503/504 as 'API not running', but keeps the backend's own JSON 503", () => {
    for (const st of [502, 503, 504]) expect(failureFromBody(st, null)).toMatchObject({ code: "network", message: "Cannot reach the API server" });
    expect(hintFor(failureFromBody(502, "<html>bad gateway</html>"))).toContain("python -m app.cli serve");
    expect(failureFromBody(503, { error: { code: "llm_not_configured", message: "No LLM" } }).code).toBe("llm_not_configured");
    expect(failureFromBody(500, null).code).toBe("http_500");
  });
  it("only mentions a request id when there is one", () => {
    expect(hintFor(failureFromBody(500, null))).toBeUndefined();
    expect(hintFor(failureFromBody(500, { error: { code: "internal_error", message: "boom", request_id: "r1" } }))).toContain("request id");
  });
  it("classifies thrown errors", () => {
    expect(failureFromThrown(new TypeError("Failed to fetch"))).toMatchObject({ code: "network", status: 0 });
    expect(failureFromThrown(new DOMException("x", "AbortError")).code).toBe("aborted");
    const own = new ApiFailure(1, "x", "y");
    expect(failureFromThrown(own)).toBe(own);
  });
  it("call() returns data, throws structured failures and maps network errors", async () => {
    const ok = new Response("{}", { status: 200 });
    await expect(call(async () => ({ data: { a: 1 }, response: ok }))).resolves.toEqual({ a: 1 });
    const bad = new Response("", { status: 404 });
    await expect(call(async () => ({ error: { error: { code: "chunk_not_found", message: "gone" } }, response: bad }))).rejects.toMatchObject({ code: "chunk_not_found", status: 404 });
    await expect(call(async () => { throw new TypeError("fetch failed"); })).rejects.toMatchObject({ code: "network" });
  });
});
