/**
 * Shared axis tick selection for Plot2D, Show1D, ShowPDF, and ShowReconstruction.
 */

export interface NiceTicksResult {
  values: number[];
  labels: string[];
}

export const DEFAULT_TICK_FACTORS = [1, 2, 5, 10] as const;
export const HALF_STEP_TICK_FACTORS = [1, 2, 2.5, 5, 10] as const;

/**
 * Compute clean round ticks inside `[low, high]` at multiples of `factors * 10^k`,
 * formatting labels without floating-point step drift or unnecessary exponents.
 */
export function niceTicks(
  low: number,
  high: number,
  maxCount = 5,
  factors: readonly number[] = DEFAULT_TICK_FACTORS,
  stepMode: "ceil" | "floor" = "ceil",
): NiceTicksResult {
  if (!Number.isFinite(low) || !Number.isFinite(hiOrLow(high)) || low === high) {
    const val = Number.isFinite(low) ? low : 0;
    return { values: [val], labels: [String(val)] };
  }
  const lo = Math.min(low, high);
  const hi = Math.max(low, high);
  const raw = (hi - lo) / Math.max(1, maxCount);
  const power = 10 ** Math.floor(Math.log10(raw));
  let factor: number;
  if (stepMode === "floor") {
    factor = factors[0];
    for (const c of factors) {
      if (c * power <= raw * (1 + 1e-9)) factor = c;
    }
  } else {
    factor = factors.find((c) => c * power >= raw * (1 - 1e-9)) ?? factors[factors.length - 1];
  }
  const step = factor * power;
  const values: number[] = [];
  for (let idx = Math.ceil(lo / step - 1e-9); idx <= Math.floor(hi / step + 1e-9); idx += 1) {
    const v = idx * step;
    values.push(v === 0 ? 0 : v);
    if (values.length > 24) break;
  }
  const safeValues = values.length > 0 ? values : [lo, hi];
  const stepDecade = Math.floor(Math.log10(step) + 1e-9);
  const extra = factor === 2.5 ? 1 : 0;
  const largest = Math.max(Math.abs(lo), Math.abs(hi));
  const exponent = largest >= 1e5 || stepDecade < -4;
  const digits = Math.max(0, (exponent ? Math.floor(Math.log10(largest)) : 0) - stepDecade + extra);
  const labels = safeValues.map((v) =>
    exponent ? (v === 0 ? "0" : v.toExponential(digits)) : v.toFixed(digits),
  );
  return { values: safeValues, labels };
}

function hiOrLow(v: number): number {
  return Number.isFinite(v) ? v : 0;
}
