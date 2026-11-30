import { API_BASE } from "../api/client";

/** Any failure talking to the API, normalised from the backend's `{"error": {...}}` body or from fetch itself. */
export class ApiFailure extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details?: unknown,
    public requestId?: string | null,
  ) {
    super(message);
    this.name = "ApiFailure";
  }
}

export function failureFromBody(status: number, body: unknown): ApiFailure {
  const e = (body as { error?: { code?: string; message?: string; details?: unknown; request_id?: string | null } } | null)?.error;
  if (e && typeof e.message === "string") return new ApiFailure(status, e.code ?? `http_${status}`, e.message, e.details, e.request_id);
  // 502/503/504 WITHOUT our JSON error body come from a proxy (Vite dev proxy, nginx...) that could not
  // reach the backend: the API is not running. (The backend's own 503s always carry a JSON body.)
  if (status === 502 || status === 503 || status === 504) return new ApiFailure(status, "network", "Cannot reach the API server");
  return new ApiFailure(status, `http_${status}`, `The server answered ${status}`);
}

export async function failureFromResponse(res: Response): Promise<ApiFailure> {
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* not JSON */
  }
  return failureFromBody(res.status, body);
}

/** fetch rejected: aborted by us, or the server could not be reached. */
export function failureFromThrown(e: unknown): ApiFailure {
  if (e instanceof ApiFailure) return e;
  if (e instanceof DOMException && e.name === "AbortError") return new ApiFailure(0, "aborted", "Stopped");
  return new ApiFailure(0, "network", "Cannot reach the API server");
}

/** What the user can do about it. */
export function hintFor(f: ApiFailure): string | undefined {
  switch (f.code) {
    case "network":
      return "Is the backend running? Start it with: python -m app.cli serve";
    case "llm_not_configured":
      return "Uploading, the knowledge graph and settings still work; only chat and benchmarks need an LLM.";
    case "unsupported_file_type":
    case "file_content_mismatch":
      return "Upload PDF, DOCX or JSON files.";
    case "file_too_large":
      return "Split the document or raise the server's upload limit.";
    case "sources_missing":
      return "Restore the original files (or re-ingest the documents) before re-indexing; the index was not changed.";
    case "chunk_not_found":
      return "The index changed since this answer was produced. Ask the question again.";
    default:
      return f.status >= 500 && f.requestId ? "This is a server error; quote the request id when reporting it." : undefined;
  }
}

/**
 * Resolve an openapi-fetch result: data on success, a thrown ApiFailure otherwise. `T` is the caller's
 * declared response shape (see api/responses.ts) for endpoints whose generated type is still `{}`.
 */
export async function call<T>(fn: () => Promise<{ data?: unknown; error?: unknown; response: Response }>): Promise<T> {
  let r;
  try {
    r = await fn();
  } catch (e) {
    throw failureFromThrown(e);
  }
  if (r.error !== undefined || !r.response.ok) throw failureFromBody(r.response.status, r.error);
  return r.data as T;
}

/** POST and return the SSE body. Errors raised before streaming starts are normal JSON errors. */
export async function postStream(path: string, init: { body?: BodyInit; headers?: HeadersInit; signal?: AbortSignal }): Promise<ReadableStream<Uint8Array>> {
  let res: Response;
  try {
    res = await fetch(API_BASE + path, { method: "POST", ...init });
  } catch (e) {
    throw failureFromThrown(e);
  }
  if (!res.ok) throw await failureFromResponse(res);
  if (!res.body || !(res.headers.get("content-type") ?? "").includes("text/event-stream"))
    throw new ApiFailure(res.status, "bad_stream", "The server did not return an event stream");
  return res.body;
}
