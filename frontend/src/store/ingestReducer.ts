import type { StepEvent } from "../api/responses";

/** The six pipeline steps, in the order and with the names the backend emits. */
export const STEP_DEFS = [
  { n: 1, key: "ingestion", label: "Load", short: "Load" },
  { n: 2, key: "chunk_and_extract", label: "Chunk & extract", short: "Chunk" },
  { n: 3, key: "normalise", label: "Normalise", short: "Normalise" },
  { n: 4, key: "embed", label: "Embed", short: "Embed" },
  { n: 5, key: "dual_index", label: "Index", short: "Index" },
  { n: 6, key: "engine_ready", label: "Engines ready", short: "Engines" },
] as const;

export type StepStatus = "pending" | "running" | "done" | "error";
export interface StepState {
  status: StepStatus;
  done: number | null;
  total: number | null;
}

export const initialSteps = (): StepState[] => STEP_DEFS.map(() => ({ status: "pending", done: null, total: null }));

/** Fold one SSE `step` event into the step list (never moves a finished step backwards). */
export function applyStepEvent(steps: StepState[], ev: Pick<StepEvent, "step" | "status" | "done" | "total">): StepState[] {
  const i = ev.step - 1;
  if (!Number.isInteger(i) || i < 0 || i >= steps.length) return steps;
  return steps.map((s, k) => {
    if (k < i) return s.status === "done" ? s : { ...s, status: "done" }; // an event for step n implies steps < n finished
    if (k > i) return s;
    if (s.status === "done" && ev.status !== "done") return s;
    return { status: ev.status === "done" ? "done" : "running", done: ev.done, total: ev.total };
  });
}

/** Mark the step that was in flight (else the next pending one) as failed. */
export function failActiveStep(steps: StepState[]): StepState[] {
  let i = steps.findIndex((s) => s.status === "running");
  if (i < 0) i = steps.findIndex((s) => s.status === "pending");
  if (i < 0) return steps;
  return steps.map((s, k) => (k === i ? { ...s, status: "error" } : s));
}

export function stepCaption(s: StepState): string {
  if (s.status === "running" && s.done != null && s.total) return `${s.done}/${s.total}`;
  return { pending: "waiting", running: "running", done: "done", error: "failed" }[s.status];
}

export function allDone(steps: StepState[]): boolean {
  return steps.every((s) => s.status === "done");
}
