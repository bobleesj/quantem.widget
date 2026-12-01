import type { VolumeArray } from "../format";
import { COLORMAPS } from "../display/colormaps";

export type VolumeDiffMode = "signed" | "abs";
export type VolumeDiffAlign = "raw" | "zero-mean" | "gain-offset";

export interface VolumeDiffClipBounds {
  shape: readonly [number, number, number];
  min: readonly [number, number, number];
  max: readonly [number, number, number];
}

export interface VolumeDiffOptions {
  align?: VolumeDiffAlign;
  clipBounds?: VolumeDiffClipBounds;
}

export interface VolumeDiffResult {
  data: Float32Array;
  maxAbs: number;
  robustMaxAbs: number;
  minVal: number;
  maxVal: number;
  rmse: number;
  nrmse: number;
  mae: number;
  pearsonR: number;
  meanBias: number;
  gainScale: number;
  count: number;
  clipped: boolean;
}

// Dark-centered diverging LUT (cyan -> deep cobalt -> #10141c -> crimson -> warm ember)
const ICEFIRE_POINTS: readonly number[][] = [
  [86, 212, 250],
  [33, 150, 224],
  [21, 76, 138],
  [16, 20, 28],
  [148, 32, 62],
  [224, 78, 52],
  [253, 168, 72],
];

function buildLut256(points: readonly number[][]): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const pos = (i / 255) * (points.length - 1);
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const p0 = points[Math.min(idx, points.length - 1)];
    const p1 = points[Math.min(idx + 1, points.length - 1)];
    lut[i * 3 + 0] = Math.round(p0[0] + frac * (p1[0] - p0[0]));
    lut[i * 3 + 1] = Math.round(p0[1] + frac * (p1[1] - p0[1]));
    lut[i * 3 + 2] = Math.round(p0[2] + frac * (p1[2] - p0[2]));
  }
  return lut;
}

export const ICEFIRE_LUT = buildLut256(ICEFIRE_POINTS);

export function getDiffColormapLut(name: string): Uint8Array {
  if (name === "icefire") return ICEFIRE_LUT;
  return COLORMAPS[name] ?? COLORMAPS.RdBu_r ?? COLORMAPS.plasma;
}

/**
 * Compute voxel-wise 3D difference ``B - A`` (or ``|B - A|``) with optional
 * DC / affine alignment, active clip-box ROI statistics, numerically stable
 * shifted-sum Pearson ``r``, and outlier-resistant ``robustMaxAbs``.
 */
export function computeVolumeDiff(
  volA: VolumeArray | null | undefined,
  volB: VolumeArray | null | undefined,
  mode: VolumeDiffMode = "signed",
  options: VolumeDiffOptions = {},
): VolumeDiffResult {
  if (!volA || !volB) {
    return {
      data: new Float32Array(0),
      maxAbs: 0,
      robustMaxAbs: 0,
      minVal: 0,
      maxVal: 0,
      rmse: 0,
      nrmse: 0,
      mae: 0,
      pearsonR: 0,
      meanBias: 0,
      gainScale: 1,
      count: 0,
      clipped: false,
    };
  }
  const n = Math.min(volA.length, volB.length);
  const out = new Float32Array(n);
  if (n === 0) {
    return {
      data: out,
      maxAbs: 0,
      robustMaxAbs: 0,
      minVal: 0,
      maxVal: 0,
      rmse: 0,
      nrmse: 0,
      mae: 0,
      pearsonR: 0,
      meanBias: 0,
      gainScale: 1,
      count: 0,
      clipped: false,
    };
  }

  const align: VolumeDiffAlign = options.align ?? "raw";
  const isAbs = mode === "abs";

  // Determine active ROI bounds
  let s0 = 0;
  let s1 = 1;
  let r0 = 0;
  let r1 = 1;
  let c0 = 0;
  let c1 = n;
  let nS = 1;
  let nR = 1;
  let nC = n;
  let clipped = false;
  if (options.clipBounds) {
    const [shapeS, shapeR, shapeC] = options.clipBounds.shape;
    if (shapeS > 0 && shapeR > 0 && shapeC > 0 && shapeS * shapeR * shapeC <= n) {
      nS = shapeS;
      nR = shapeR;
      nC = shapeC;
      const bMin = options.clipBounds.min;
      const bMax = options.clipBounds.max;
      s0 = Math.max(0, Math.min(nS - 1, Math.floor(bMin[0] * nS)));
      s1 = Math.max(s0 + 1, Math.min(nS, Math.ceil(bMax[0] * nS)));
      r0 = Math.max(0, Math.min(nR - 1, Math.floor(bMin[1] * nR)));
      r1 = Math.max(r0 + 1, Math.min(nR, Math.ceil(bMax[1] * nR)));
      c0 = Math.max(0, Math.min(nC - 1, Math.floor(bMin[2] * nC)));
      c1 = Math.max(c0 + 1, Math.min(nC, Math.ceil(bMax[2] * nC)));
      clipped = s0 > 0 || s1 < nS || r0 > 0 || r1 < nR || c0 > 0 || c1 < nC;
    }
  }

  // Pass 1: Shifted first-sample sums over ROI for cancellation-free mean, var, cov, and alignment
  let count = 0;
  let a0 = 0;
  let b0 = 0;
  let hasAnchor = false;
  let sumDA = 0;
  let sumDB = 0;
  let sumDA2 = 0;
  let sumDB2 = 0;
  let sumDAB = 0;

  const sliceStride = nR * nC;
  for (let s = s0; s < s1; s++) {
    const sOff = s * sliceStride;
    for (let r = r0; r < r1; r++) {
      const rOff = sOff + r * nC;
      for (let c = c0; c < c1; c++) {
        const idx = rOff + c;
        const a = volA[idx];
        const b = volB[idx];
        if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
        if (!hasAnchor) {
          a0 = a;
          b0 = b;
          hasAnchor = true;
        }
        const da = a - a0;
        const db = b - b0;
        sumDA += da;
        sumDB += db;
        sumDA2 += da * da;
        sumDB2 += db * db;
        sumDAB += da * db;
        count++;
      }
    }
  }

  if (count === 0) {
    return {
      data: out,
      maxAbs: 0,
      robustMaxAbs: 0,
      minVal: 0,
      maxVal: 0,
      rmse: 0,
      nrmse: 0,
      mae: 0,
      pearsonR: 0,
      meanBias: 0,
      gainScale: 1,
      count: 0,
      clipped,
    };
  }

  const meanDA = sumDA / count;
  const meanDB = sumDB / count;
  const meanA = a0 + meanDA;
  const meanB = b0 + meanDB;
  const meanBias = meanB - meanA;

  const ssA = Math.max(0, sumDA2 - count * meanDA * meanDA);
  const ssB = Math.max(0, sumDB2 - count * meanDB * meanDB);
  const ssAB = sumDAB - count * meanDA * meanDB;

  const denom = Math.sqrt(ssA * ssB);
  const epsScale = Math.max(1e-30, (Math.abs(meanA) * Math.abs(meanA) + Math.abs(meanB) * Math.abs(meanB)) * 1e-24);

  let gainScale = 1;
  let offsetShift = 0;
  if (align === "zero-mean") {
    offsetShift = -meanBias;
  } else if (align === "gain-offset") {
    // Fit B_hat = gainScale * A + beta => diff = B - (gainScale * A + beta)
    if (ssA > epsScale) {
      gainScale = ssAB / ssA;
      offsetShift = -(meanB - gainScale * meanA);
    } else {
      offsetShift = -meanBias;
    }
  }

  // Pass 2: Materialize aligned residual & compute RMSE, MAE, min, max, maxAbs
  let sumSqDiff = 0;
  let sumAbsDiff = 0;
  let maxAbs = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let s = s0; s < s1; s++) {
    const sOff = s * sliceStride;
    for (let r = r0; r < r1; r++) {
      const rOff = sOff + r * nC;
      for (let c = c0; c < c1; c++) {
        const idx = rOff + c;
        const a = volA[idx];
        const b = volB[idx];
        if (!Number.isFinite(a) || !Number.isFinite(b)) {
          out[idx] = 0;
          continue;
        }
        const diff = align === "raw"
          ? b - a
          : align === "zero-mean"
            ? (b - a) + offsetShift
            : b - (gainScale * a) + offsetShift;
        const absDiff = Math.abs(diff);
        const val = isAbs ? absDiff : diff;
        out[idx] = val;
        sumSqDiff += diff * diff;
        sumAbsDiff += absDiff;
        if (absDiff > maxAbs) maxAbs = absDiff;
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
      }
    }
  }

  const rmse = Math.sqrt(sumSqDiff / count);
  const stdA = Math.sqrt(ssA / count);
  const nrmse = stdA > 1e-12 ? rmse / stdA : 0;
  const mae = sumAbsDiff / count;

  let pearsonR = 0;
  if (ssA > epsScale && ssB > epsScale && denom > 0) {
    pearsonR = Math.max(-1, Math.min(1, ssAB / denom));
  } else if (sumSqDiff <= epsScale * count) {
    pearsonR = 1;
  }

  // Robust symmetric display bound (p99.5 of non-trivial |diff| capped to [min(maxAbs, 3*rmse), maxAbs])
  let robustMaxAbs = maxAbs;
  if (maxAbs > 0) {
    const roiTotal = (s1 - s0) * (r1 - r0) * (c1 - c0);
    const stride = Math.max(1, Math.floor(roiTotal / 65536));
    const sampleBuf = new Float32Array(Math.min(65536, roiTotal));
    let mCount = 0;
    const minActive = maxAbs * 1e-6;
    let linearIdx = 0;
    for (let s = s0; s < s1 && mCount < sampleBuf.length; s++) {
      const sOff = s * sliceStride;
      for (let r = r0; r < r1 && mCount < sampleBuf.length; r++) {
        const rOff = sOff + r * nC;
        for (let c = c0; c < c1 && mCount < sampleBuf.length; c++) {
          if (linearIdx % stride === 0) {
            const m = Math.abs(out[rOff + c]);
            if (Number.isFinite(m) && m > minActive) {
              sampleBuf[mCount++] = m;
            }
          }
          linearIdx++;
        }
      }
    }
    if (mCount >= 16) {
      const filled = sampleBuf.subarray(0, mCount);
      filled.sort();
      const p995 = filled[Math.min(mCount - 1, Math.floor(mCount * 0.995))];
      robustMaxAbs = Math.min(maxAbs, Math.max(p995, 3 * rmse));
    } else if (rmse > 0) {
      robustMaxAbs = Math.min(maxAbs, Math.max(maxAbs * 0.25, 3 * rmse));
    }
  }

  return {
    data: out,
    maxAbs,
    robustMaxAbs,
    minVal: Number.isFinite(minVal) ? minVal : 0,
    maxVal: Number.isFinite(maxVal) ? maxVal : 0,
    rmse,
    nrmse,
    mae,
    pearsonR,
    meanBias,
    gainScale,
    count,
    clipped,
  };
}
