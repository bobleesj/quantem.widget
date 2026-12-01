import type { VolumeArray } from "../format";

export type VolumeDiffMode = "signed" | "abs";

export interface VolumeDiffResult {
  data: Float32Array;
  maxAbs: number;
  robustMaxAbs: number;
  minVal: number;
  maxVal: number;
  rmse: number;
  mae: number;
  pearsonR: number;
  count: number;
}

/**
 * Compute voxel-wise 3D difference ``B - A`` (or ``|B - A|``) plus RMSE, MAE,
 * and Pearson correlation ``r`` in a single pass over typed arrays.
 */
export function computeVolumeDiff(
  volA: VolumeArray | null | undefined,
  volB: VolumeArray | null | undefined,
  mode: VolumeDiffMode = "signed",
): VolumeDiffResult {
  if (!volA || !volB) {
    return {
      data: new Float32Array(0),
      maxAbs: 0,
      robustMaxAbs: 0,
      minVal: 0,
      maxVal: 0,
      rmse: 0,
      mae: 0,
      pearsonR: 0,
      count: 0,
    };
  }
  const n = Math.min(volA.length, volB.length);
  const out = new Float32Array(n);
  const isAbs = mode === "abs";

  let count = 0;
  let sumA = 0;
  let sumB = 0;
  let sumA2 = 0;
  let sumB2 = 0;
  let sumAB = 0;
  let sumSqDiff = 0;
  let sumAbsDiff = 0;
  let maxAbs = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let i = 0; i < n; i++) {
    const a = volA[i];
    const b = volB[i];
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      out[i] = 0;
      continue;
    }
    const diff = b - a;
    const absDiff = Math.abs(diff);
    const val = isAbs ? absDiff : diff;
    out[i] = val;

    count++;
    sumA += a;
    sumB += b;
    sumA2 += a * a;
    sumB2 += b * b;
    sumAB += a * b;
    sumSqDiff += diff * diff;
    sumAbsDiff += absDiff;
    if (absDiff > maxAbs) maxAbs = absDiff;
    if (val < minVal) minVal = val;
    if (val > maxVal) maxVal = val;
  }

  if (count === 0) {
    return { data: out, maxAbs: 0, robustMaxAbs: 0, minVal: 0, maxVal: 0, rmse: 0, mae: 0, pearsonR: 0, count: 0 };
  }

  const rmse = Math.sqrt(sumSqDiff / count);
  const mae = sumAbsDiff / count;
  const varA = Math.max(0, sumA2 - (sumA * sumA) / count);
  const varB = Math.max(0, sumB2 - (sumB * sumB) / count);
  const denom = Math.sqrt(varA * varB);
  let pearsonR = 0;
  if (denom > 1e-12) {
    const cov = sumAB - (sumA * sumB) / count;
    pearsonR = Math.max(-1, Math.min(1, cov / denom));
  } else if (sumSqDiff <= 1e-12) {
    // Identical constant volumes
    pearsonR = 1;
  }

  // Robust symmetric display bound (p99 of |diff|, floored at 3*RMSE) prevents outlier voxels from compressing contrast.
  let robustMaxAbs = maxAbs;
  if (maxAbs > 0) {
    const stride = Math.max(1, Math.floor(n / 65536));
    const mags: number[] = [];
    for (let i = 0; i < n; i += stride) {
      const m = Math.abs(out[i]);
      if (Number.isFinite(m) && m > 0) mags.push(m);
    }
    if (mags.length >= 16) {
      mags.sort((x, y) => x - y);
      const p99 = mags[Math.min(mags.length - 1, Math.floor(mags.length * 0.99))];
      robustMaxAbs = Math.min(maxAbs, Math.max(p99, 2.5 * rmse, maxAbs * 0.15));
    }
  }

  return {
    data: out,
    maxAbs,
    robustMaxAbs,
    minVal: Number.isFinite(minVal) ? minVal : 0,
    maxVal: Number.isFinite(maxVal) ? maxVal : 0,
    rmse,
    mae,
    pearsonR,
    count,
  };
}
