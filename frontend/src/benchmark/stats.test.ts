import { describe, expect, it } from "vitest";
import { boxStats, ci95, mean, niceTicks, quantile, sd } from "./stats";

describe("stats", () => {
  it("mean and sd never invent a value for too little data", () => {
    expect(mean([])).toBeNull();
    expect(mean([1, 2, 3, 6])).toBe(3);
    expect(sd([5])).toBeNull();
    expect(sd([2, 4, 4, 4, 5, 5, 7, 9])).toBeCloseTo(2.138, 3); // sample sd
  });
  it("quantiles interpolate like numpy (the backend's p50/p95)", () => {
    const s = [1, 2, 3, 4];
    expect(quantile(s, 0.5)).toBe(2.5);
    expect(quantile(s, 0.25)).toBe(1.75);
    expect(quantile(s, 0.95)).toBeCloseTo(3.85, 10);
    expect(quantile([7], 0.9)).toBe(7);
    expect(quantile([], 0.5)).toBeNull();
  });
  it("95% CI of the mean uses the t distribution for small n", () => {
    expect(ci95([1])).toBeNull();
    const [lo, hi] = ci95([10, 12])!; // n=2: t = 12.706, sd = 1.414
    expect(lo).toBeCloseTo(11 - 12.706 * (1.4142 / Math.SQRT2), 1);
    expect(hi - lo).toBeGreaterThan(20); // two samples say almost nothing
    const big = Array.from({ length: 100 }, (_, i) => (i % 2 ? 1 : 0));
    const [l2, h2] = ci95(big)!;
    expect(h2 - l2).toBeLessThan(0.25);
    expect((l2 + h2) / 2).toBeCloseTo(0.5, 6);
  });
  it("box statistics: quartiles, whiskers within 1.5 IQR, outliers beyond", () => {
    const b = boxStats([1, 2, 3, 4, 5, 6, 7, 8, 9, 100])!;
    expect([b.n, b.min, b.max]).toEqual([10, 1, 100]);
    expect(b.median).toBe(5.5);
    expect(b.q1).toBeCloseTo(3.25, 10);
    expect(b.q3).toBeCloseTo(7.75, 10);
    expect(b.outliers).toEqual([100]);
    expect(b.highWhisker).toBe(9);
    expect(b.lowWhisker).toBe(1);
    const one = boxStats([42])!;
    expect([one.q1, one.median, one.q3, one.lowWhisker, one.highWhisker, one.outliers.length]).toEqual([42, 42, 42, 42, 42, 0]);
    expect(boxStats([])).toBeNull();
  });
  it("nice ticks cover the range with round steps", () => {
    expect(niceTicks(1)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(1200)).toEqual([0, 500, 1000, 1500]); // steps are 1, 2 or 5 x 10^k, and the last tick covers the max
    const t = niceTicks(37);
    expect(t[0]).toBe(0);
    expect(t.at(-1)!).toBeGreaterThanOrEqual(37);
    expect(niceTicks(0)).toEqual([0, 1]);
  });
});
