import { describe, expect, it } from "vitest";
import { allDone, applyStepEvent, failActiveStep, initialSteps, stepCaption } from "./ingestReducer";

const ev = (step: number, status: "running" | "done", done: number | null = null, total: number | null = null) => ({ step, status, done, total });

describe("ingest step reducer", () => {
  it("starts with six pending steps", () => {
    const s = initialSteps();
    expect(s).toHaveLength(6);
    expect(s.every((x) => x.status === "pending")).toBe(true);
  });

  it("tracks running progress and completion of a step", () => {
    let s = applyStepEvent(initialSteps(), ev(2, "running", 8, 22));
    expect(s[1]).toEqual({ status: "running", done: 8, total: 22 });
    expect(stepCaption(s[1]!)).toBe("8/22");
    s = applyStepEvent(s, ev(2, "done", 22, 22));
    expect(s[1]!.status).toBe("done");
  });

  it("an event for step n marks earlier steps done (missed events cannot leave a hole)", () => {
    const s = applyStepEvent(initialSteps(), ev(4, "running", 0, 22));
    expect(s.map((x) => x.status)).toEqual(["done", "done", "done", "running", "pending", "pending"]);
  });

  it("never moves a finished step back to running", () => {
    let s = applyStepEvent(initialSteps(), ev(1, "done", 1, 1));
    s = applyStepEvent(s, ev(1, "running", 1, 1));
    expect(s[0]!.status).toBe("done");
  });

  it("ignores events for unknown steps and does not mutate its input", () => {
    const before = initialSteps();
    const snapshot = JSON.stringify(before);
    expect(applyStepEvent(before, ev(0, "running"))).toBe(before);
    expect(applyStepEvent(before, ev(7, "running"))).toBe(before);
    applyStepEvent(before, ev(3, "running"));
    expect(JSON.stringify(before)).toBe(snapshot);
  });

  it("fails the in-flight step, else the next pending one", () => {
    const running = applyStepEvent(initialSteps(), ev(3, "running"));
    expect(failActiveStep(running).map((x) => x.status)).toEqual(["done", "done", "error", "pending", "pending", "pending"]);
    const idle = applyStepEvent(initialSteps(), ev(2, "done"));
    expect(failActiveStep(idle)[2]!.status).toBe("error");
    const finished = [1, 2, 3, 4, 5, 6].reduce((s, n) => applyStepEvent(s, ev(n, "done")), initialSteps());
    expect(allDone(finished)).toBe(true);
    expect(failActiveStep(finished)).toBe(finished);
  });
});
