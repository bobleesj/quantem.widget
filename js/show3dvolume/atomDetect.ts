/**
 * Client-side 3D Difference-of-Gaussians (DoG) peak/atom detector & contrast-based
 * vacuum floor estimator for Show3DVolume. Mirrors quantem.tomography.atom_trace.seed_peaks
 * with parabolic sub-voxel refinement and O(M) 3D spatial-hash minimum-spacing NMS.
 */
import type { VolumeArray } from "../format";
import { signedLog1p } from "../display/stats";

export interface VolumeMarker {
  slice: number;
  row: number;
  col: number;
  intensity?: number;
  label?: string;
  color?: string;
  panel?: number;
  radius?: number;
  species?: number;
  source?: "user" | "auto";
}

export type AtomDetectMode = "contrast" | "quantile";
export type AtomDetectPolarity = "bright" | "dark";

export interface AtomDetectOptions {
  mode?: AtomDetectMode;
  polarity?: AtomDetectPolarity;
  sensitivity?: number; // 0..1 (default 0.6)
  sigmaRC?: number;
  sigmaZ?: number;
  minSpacingVox?: number | "auto";
  maxAtoms?: number;
  clipMin?: readonly [number, number, number]; // [slice, row, col] normalized 0..1
  clipMax?: readonly [number, number, number]; // [slice, row, col] normalized 0..1
  dataMin?: number;
  dataMax?: number;
  vminNorm?: number; // 0..1 over data range (or log-mapped range)
  vmaxNorm?: number; // 0..1
  thresholdFloor?: number; // 0..1
  logScale?: boolean;
  flip?: boolean;
  classifySpecies?: boolean;
  speciesCount?: 2 | 3;
  voxelSizeA?: readonly [number, number, number] | readonly number[];
  panel?: number;
}

export interface AtomDetectResult {
  markers: VolumeMarker[];
  spacingVox: number;
  spacingA: number | null;
  medianNNVox: number | null;
  medianIntensity: number;
  thresholdUsed: number;
  elapsedMs: number;
}

export const SPECIES_COLORS = ["#ffd166", "#4cc9f0", "#ff6b6b"] as const;

function makeGaussianKernel1D(sigma: number): Float32Array {
  if (!Number.isFinite(sigma) || sigma <= 0.05) {
    return new Float32Array([1]);
  }
  const radius = Math.max(1, Math.min(16, Math.ceil(sigma * 2.5)));
  const kernel = new Float32Array(radius * 2 + 1);
  const inv2Sigma2 = 1 / (2 * sigma * sigma);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-(i * i) * inv2Sigma2);
    kernel[i + radius] = w;
    sum += w;
  }
  if (sum > 0) {
    for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;
  }
  return kernel;
}

/** Separable 3D Gaussian blur `(slices, rows, cols)` with replicate border clamping. */
export function blur3DSeparable(
  src: ArrayLike<number>,
  numSlices: number,
  numRows: number,
  numCols: number,
  sigmaZ: number,
  sigmaRC: number,
  out?: Float32Array,
  scratch?: Float32Array,
): Float32Array {
  const sliceSize = numRows * numCols;
  const total = numSlices * sliceSize;
  const dst = out && out.length >= total ? out : new Float32Array(total);
  if (total === 0) return dst;
  const bufA = scratch && scratch.length >= total ? scratch : new Float32Array(total);
  const kRC = makeGaussianKernel1D(sigmaRC);
  const rRC = (kRC.length - 1) >> 1;
  const kZ = makeGaussianKernel1D(sigmaZ);
  const rZ = (kZ.length - 1) >> 1;

  if (rRC === 0) {
    if (rZ === 0 || numSlices <= 1) {
      for (let i = 0; i < total; i++) {
        const v = Number(src[i]);
        dst[i] = Number.isFinite(v) ? v : 0;
      }
      return dst;
    }
    for (let i = 0; i < total; i++) {
      const v = Number(src[i]);
      bufA[i] = Number.isFinite(v) ? v : 0;
    }
  } else {
    // 1) Col pass: src -> dst
    for (let s = 0; s < numSlices; s++) {
      const sOff = s * sliceSize;
      for (let r = 0; r < numRows; r++) {
        const rOff = sOff + r * numCols;
        for (let c = 0; c < numCols; c++) {
          let acc = 0;
          for (let k = -rRC; k <= rRC; k++) {
            let cc = c + k;
            if (cc < 0) cc = 0;
            else if (cc >= numCols) cc = numCols - 1;
            const v = Number(src[rOff + cc]);
            acc += (Number.isFinite(v) ? v : 0) * kRC[k + rRC];
          }
          dst[rOff + c] = acc;
        }
      }
    }

    // 2) Row pass: dst -> bufA (unit-stride c innermost)
    for (let s = 0; s < numSlices; s++) {
      const sOff = s * sliceSize;
      for (let r = 0; r < numRows; r++) {
        const outOff = sOff + r * numCols;
        for (let k = -rRC; k <= rRC; k++) {
          let rr = r + k;
          if (rr < 0) rr = 0;
          else if (rr >= numRows) rr = numRows - 1;
          const w = kRC[k + rRC];
          const inOff = sOff + rr * numCols;
          if (k === -rRC) {
            for (let c = 0; c < numCols; c++) bufA[outOff + c] = dst[inOff + c] * w;
          } else {
            for (let c = 0; c < numCols; c++) bufA[outOff + c] += dst[inOff + c] * w;
          }
        }
      }
    }
  }

  // 3) Slice pass: bufA -> dst
  if (rZ === 0 || numSlices <= 1) {
    dst.set(bufA.subarray(0, total));
    return dst;
  }
  for (let s = 0; s < numSlices; s++) {
    const outOff = s * sliceSize;
    for (let k = -rZ; k <= rZ; k++) {
      let ss = s + k;
      if (ss < 0) ss = 0;
      else if (ss >= numSlices) ss = numSlices - 1;
      const w = kZ[k + rZ];
      const inOff = ss * sliceSize;
      if (k === -rZ) {
        for (let idx = 0; idx < sliceSize; idx++) dst[outOff + idx] = bufA[inOff + idx] * w;
      } else {
        for (let idx = 0; idx < sliceSize; idx++) dst[outOff + idx] += bufA[inOff + idx] * w;
      }
    }
  }
  return dst;
}

function sampleStats(arr: ArrayLike<number>, length: number, maxSamples = 16384): {
  median: number;
  mad: number;
  quantile: (q: number) => number;
} {
  if (length <= 0) return { median: 0, mad: 0, quantile: () => 0 };
  const samples: number[] = [];
  const step = Math.max(1, Math.floor(length / maxSamples));
  for (let i = 0; i < length; i += step) {
    const v = Number(arr[i]);
    if (Number.isFinite(v)) samples.push(v);
  }
  if (samples.length === 0) return { median: 0, mad: 0, quantile: () => 0 };
  samples.sort((a, b) => a - b);
  const n = samples.length;
  const median = samples[n >> 1];
  const absDev = new Float32Array(n);
  for (let i = 0; i < n; i++) absDev[i] = Math.abs(samples[i] - median);
  absDev.sort();
  const mad = 1.4826 * absDev[n >> 1];
  const quantile = (q: number) => {
    const clamped = Math.max(0, Math.min(1, q));
    return samples[Math.min(n - 1, Math.floor(clamped * (n - 1)))];
  };
  return { median, mad, quantile };
}

function toDisplayIntensity(
  raw: number,
  dataMin: number,
  dataMax: number,
  vminNorm: number,
  vmaxNorm: number,
  logScale: boolean,
  flip: boolean,
): number {
  if (!Number.isFinite(raw)) return 0;
  let value: number;
  if (logScale) {
    if (dataMax <= dataMin) {
      value = 0.5;
    } else {
      const logVal = signedLog1p(raw);
      const logMin = signedLog1p(dataMin);
      const logMax = signedLog1p(dataMax);
      const span = logMax - logMin;
      value = span <= 0 ? 0.5 : Math.max(0, Math.min(1, (logVal - logMin) / span));
    }
  } else {
    const span = dataMax - dataMin;
    value = span <= 0 ? 0.5 : Math.max(0, Math.min(1, (raw - dataMin) / span));
  }
  if (vmaxNorm <= vminNorm) return 0.5;
  let norm = Math.max(0, Math.min(1, (value - vminNorm) / (vmaxNorm - vminNorm)));
  if (flip) norm = 1 - norm;
  return norm;
}

/**
 * Estimate a clean normalized `thresholdFloor` in `[0.04, 0.72]` from the
 * active contrast window to suppress diffuse background/vacuum while keeping peaks crisp.
 */
export function estimateAutoVacuumFloor(
  volume: VolumeArray,
  dataMin: number,
  dataMax: number,
  vminNorm: number,
  vmaxNorm: number,
  logScale: boolean,
  flip: boolean,
): number {
  const n = volume.length;
  if (n === 0) return 0.1;
  const maxSamples = 16384;
  const step = Math.max(1, Math.floor(n / maxSamples));
  const vals: number[] = [];
  for (let i = 0; i < n; i += step) {
    vals.push(toDisplayIntensity(volume[i], dataMin, dataMax, vminNorm, vmaxNorm, logScale, flip));
  }
  const { median, mad, quantile } = sampleStats(vals, vals.length, maxSamples);
  const p75 = quantile(0.75);
  const p95 = quantile(0.95);
  const floorCandidate = Math.max(median + Math.max(1.25 * mad, 0.04), p75 * 0.55);
  const safeCap = Math.max(0.06, p95 * 0.8);
  return Number(Math.max(0.04, Math.min(0.72, Math.min(floorCandidate, safeCap))).toFixed(3));
}

function estimateMedianNearestNeighbor(
  candidates: { slice: number; row: number; col: number }[],
  sampleLimit = 150,
  axisScale: readonly [number, number, number] = [1, 1, 1],
): number | null {
  const m = Math.min(candidates.length, sampleLimit);
  if (m < 3) return null;
  const [sz, sr, sc] = axisScale;
  const dists: number[] = [];
  for (let i = 0; i < m; i++) {
    const a = candidates[i];
    let bestSq = Infinity;
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      const b = candidates[j];
      const ds = (a.slice - b.slice) * sz;
      const dr = (a.row - b.row) * sr;
      const dc = (a.col - b.col) * sc;
      const dSq = ds * ds + dr * dr + dc * dc;
      if (dSq > 1e-6 && dSq < bestSq) bestSq = dSq;
    }
    if (Number.isFinite(bestSq)) dists.push(Math.sqrt(bestSq));
  }
  if (dists.length === 0) return null;
  dists.sort((a, b) => a - b);
  return dists[dists.length >> 1];
}

function assignSpecies(markers: VolumeMarker[], kWanted: 2 | 3): void {
  if (markers.length < 4) return;
  const vals = markers.map((m) => m.intensity ?? 0);
  let minV = Infinity;
  let maxV = -Infinity;
  for (const v of vals) {
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  if (!(maxV > minV + 1e-8)) return;

  const k = Math.min(kWanted, markers.length);
  const centroids = Array.from({ length: k }, (_, i) => minV + ((i + 0.5) / k) * (maxV - minV));
  const labels = new Int32Array(markers.length);
  for (let iter = 0; iter < 10; iter++) {
    for (let i = 0; i < markers.length; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = Math.abs(vals[i] - centroids[c]);
        if (d < bestD) { bestD = d; bestC = c; }
      }
      labels[i] = bestC;
    }
    const sums = new Float64Array(k);
    const counts = new Int32Array(k);
    for (let i = 0; i < markers.length; i++) {
      sums[labels[i]] += vals[i];
      counts[labels[i]] += 1;
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) centroids[c] = sums[c] / counts[c];
    }
  }
  // Order species brightest-first so species 0 is heaviest/brightest.
  const order = Array.from({ length: k }, (_, i) => i).sort((a, b) => centroids[b] - centroids[a]);
  const remap = new Int32Array(k);
  order.forEach((orig, sortedIdx) => { remap[orig] = sortedIdx; });
  for (let i = 0; i < markers.length; i++) {
    const sp = remap[labels[i]];
    markers[i].species = sp;
    markers[i].color = SPECIES_COLORS[sp % SPECIES_COLORS.length];
  }
}

/**
 * Detect 3D atomic peaks inside the active clip box using a 3D Difference-of-Gaussians
 * bandpass filter, 3x3x3 local maxima extraction, sub-voxel parabolic fit, and
 * greedy minimum-spacing NMS.
 */
export function detectAtoms3D(
  volume: VolumeArray,
  numSlices: number,
  numRows: number,
  numCols: number,
  options: AtomDetectOptions = {},
): AtomDetectResult {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const mode: AtomDetectMode = options.mode ?? "contrast";
  const flip = Boolean(options.flip);
  const polarity: AtomDetectPolarity = options.polarity ?? (flip ? "dark" : "bright");
  const sensitivity = Math.max(0.05, Math.min(0.99, options.sensitivity ?? 0.6));
  const maxAtoms = Math.max(1, Math.round(options.maxAtoms ?? 500));

  const clipMin = options.clipMin ?? [0, 0, 0];
  const clipMax = options.clipMax ?? [1, 1, 1];
  const s0 = Math.max(0, Math.min(numSlices - 1, Math.floor(clipMin[0] * numSlices)));
  const s1 = Math.max(s0 + 1, Math.min(numSlices, Math.ceil(clipMax[0] * numSlices)));
  const r0 = Math.max(0, Math.min(numRows - 1, Math.floor(clipMin[1] * numRows)));
  const r1 = Math.max(r0 + 1, Math.min(numRows, Math.ceil(clipMax[1] * numRows)));
  const c0 = Math.max(0, Math.min(numCols - 1, Math.floor(clipMin[2] * numCols)));
  const c1 = Math.max(c0 + 1, Math.min(numCols, Math.ceil(clipMax[2] * numCols)));

  const subS = s1 - s0;
  const subR = r1 - r0;
  const subC = c1 - c0;
  if (subS < 1 || subR < 3 || subC < 3 || volume.length < numSlices * numRows * numCols) {
    return {
      markers: [],
      spacingVox: 0,
      spacingA: null,
      medianNNVox: null,
      medianIntensity: 0,
      thresholdUsed: 0,
      elapsedMs: 0,
    };
  }

  let dataMin = options.dataMin ?? Infinity;
  let dataMax = options.dataMax ?? -Infinity;
  const subSlice = subR * subC;
  const subTotal = subS * subSlice;
  const unclippedF32 = (
    s0 === 0 && r0 === 0 && c0 === 0 &&
    subS === numSlices && subR === numRows && subC === numCols &&
    volume instanceof Float32Array
  );
  const needMinMax = !Number.isFinite(dataMin) || !Number.isFinite(dataMax);
  let subVol: Float32Array;
  if (unclippedF32) {
    subVol = volume.subarray(0, subTotal);
    if (needMinMax) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < subTotal; i++) {
        const v = subVol[i];
        if (Number.isFinite(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      dataMin = lo;
      dataMax = hi;
    }
  } else {
    subVol = new Float32Array(subTotal);
    for (let ds = 0; ds < subS; ds++) {
      const srcSOff = (s0 + ds) * numRows * numCols;
      const dstSOff = ds * subSlice;
      for (let dr = 0; dr < subR; dr++) {
        const srcROff = srcSOff + (r0 + dr) * numCols + c0;
        const dstROff = dstSOff + dr * subC;
        for (let dc = 0; dc < subC; dc++) {
          const v = Number(volume[srcROff + dc]);
          const safeV = Number.isFinite(v) ? v : 0;
          subVol[dstROff + dc] = safeV;
          if (needMinMax) {
            if (safeV < dataMin) dataMin = safeV;
            if (safeV > dataMax) dataMax = safeV;
          }
        }
      }
    }
  }
  if (!Number.isFinite(dataMin) || !Number.isFinite(dataMax)) {
    dataMin = 0;
    dataMax = 1;
  }

  const vz = Number(options.voxelSizeA?.[0]) || 0;
  const vr = Number(options.voxelSizeA?.[1]) || 0;
  const vc = Number(options.voxelSizeA?.[2]) || 0;
  const calibrated = vz > 0 && vr > 0 && vc > 0;
  const sigmaRC = options.sigmaRC ?? 1.05;
  let sigmaZ = options.sigmaZ;
  if (sigmaZ === undefined) {
    if (subS <= 2) {
      sigmaZ = 0;
    } else if (calibrated) {
      const meanLat = 0.5 * (vr + vc);
      sigmaZ = Math.max(0.35, Math.min(2.5, sigmaRC * (meanLat / vz)));
    } else {
      sigmaZ = Math.min(1.05, Math.max(0.55, subS * 0.14));
    }
  }
  const sign = polarity === "dark" ? -1 : 1;

  const scratch = new Float32Array(subTotal);
  const blurLo = blur3DSeparable(subVol, subS, subR, subC, sigmaZ, sigmaRC, undefined, scratch);
  const blurHi = blur3DSeparable(subVol, subS, subR, subC, sigmaZ * 2.1, sigmaRC * 2.2, undefined, scratch);
  // Compute DoG in-place into blurLo to avoid an extra full-volume allocation
  const dog = blurLo;
  for (let i = 0; i < subTotal; i++) {
    dog[i] = sign * (blurLo[i] - blurHi[i]);
  }

  const stats = sampleStats(dog, subTotal);
  const vminNorm = options.vminNorm ?? 0;
  const vmaxNorm = options.vmaxNorm ?? 1;
  const thresholdFloor = options.thresholdFloor ?? 0;
  const logScale = Boolean(options.logScale);
  const displayFlip = polarity === "dark";

  let thresholdUsed: number;
  if (mode === "quantile") {
    const q = 0.96 + 0.038 * (1 - sensitivity);
    thresholdUsed = stats.quantile(q);
  } else {
    const kMad = 1.6 + (1 - sensitivity) * 4.4;
    thresholdUsed = stats.median + Math.max(1e-7, kMad * stats.mad);
  }

  const minDisplayContrast = mode === "contrast" ? Math.max(thresholdFloor, 0.04) : 0;

  interface Candidate {
    slice: number;
    row: number;
    col: number;
    score: number;
    intensity: number;
  }
  const candidates: Candidate[] = [];
  const zStart = (subS <= 3 || s0 === 0) ? 0 : 1;
  const zEnd = (subS <= 3 || s1 === numSlices) ? subS : subS - 1;

  for (let ds = zStart; ds < zEnd; ds++) {
    const ksMin = ds > 0 ? -1 : 0;
    const ksMax = ds < subS - 1 ? 1 : 0;
    for (let dr = 1; dr < subR - 1; dr++) {
      for (let dc = 1; dc < subC - 1; dc++) {
        const idx = ds * subSlice + dr * subC + dc;
        const centerVal = dog[idx];
        if (!(centerVal > thresholdUsed)) continue;

        const rawVal = Number(subVol[idx]);
        if (mode === "contrast") {
          const disp = toDisplayIntensity(rawVal, dataMin, dataMax, vminNorm, vmaxNorm, logScale, displayFlip);
          if (disp < minDisplayContrast) continue;
        }

        // 3x3x3 neighborhood maximum with deterministic linear-index plateau tie-break
        let isMax = true;
        for (let ks = ksMin; ks <= ksMax && isMax; ks++) {
          const sBase = (ds + ks) * subSlice;
          for (let kr = -1; kr <= 1 && isMax; kr++) {
            const rBase = sBase + (dr + kr) * subC;
            for (let kc = -1; kc <= 1; kc++) {
              if (ks === 0 && kr === 0 && kc === 0) continue;
              const nIdx = rBase + dc + kc;
              const nVal = dog[nIdx];
              if (nIdx < idx ? nVal >= centerVal : nVal > centerVal) {
                isMax = false;
                break;
              }
            }
          }
        }
        if (!isMax) continue;

        // Per-axis sub-voxel parabolic refinement clamped to [-0.5, 0.5]
        let offS = 0;
        if (ds > 0 && ds < subS - 1) {
          const vLo = dog[idx - subSlice];
          const vHi = dog[idx + subSlice];
          const denom = vLo - 2 * centerVal + vHi;
          if (Math.abs(denom) > 1e-8) {
            offS = Math.max(-0.5, Math.min(0.5, (0.5 * (vLo - vHi)) / denom));
          }
        }
        const rLo = dog[idx - subC];
        const rHi = dog[idx + subC];
        const denomR = rLo - 2 * centerVal + rHi;
        const offR = Math.abs(denomR) > 1e-8 ? Math.max(-0.5, Math.min(0.5, (0.5 * (rLo - rHi)) / denomR)) : 0;

        const cLo = dog[idx - 1];
        const cHi = dog[idx + 1];
        const denomC = cLo - 2 * centerVal + cHi;
        const offC = Math.abs(denomC) > 1e-8 ? Math.max(-0.5, Math.min(0.5, (0.5 * (cLo - cHi)) / denomC)) : 0;

        candidates.push({
          slice: s0 + ds + offS,
          row: r0 + dr + offR,
          col: c0 + dc + offC,
          score: centerVal,
          intensity: Number.isFinite(rawVal) ? rawVal : 0,
        });
      }
    }
  }

  // Brightest/strongest first
  candidates.sort((a, b) => b.score - a.score);

  const nmsScale: readonly [number, number, number] = calibrated ? [vz, vr, vc] : [1, 1, 1];
  const meanStep = calibrated ? (vz + vr + vc) / 3 : 1;
  let spacingVox: number;
  let nmsRadius: number;
  if (typeof options.minSpacingVox === "number" && Number.isFinite(options.minSpacingVox)) {
    spacingVox = Math.max(0, options.minSpacingVox);
    nmsRadius = spacingVox * meanStep;
  } else {
    const estNN = estimateMedianNearestNeighbor(candidates, 150, nmsScale);
    if (calibrated) {
      const estVox = estNN !== null ? estNN / Math.max(1e-4, meanStep) : 2.5;
      spacingVox = estNN !== null ? Math.max(2.0, Math.min(20.0, estVox * 0.7)) : 2.5;
      nmsRadius = estNN !== null ? Math.max(2.0 * meanStep, Math.min(20.0 * meanStep, estNN * 0.7)) : 2.5 * meanStep;
    } else {
      spacingVox = estNN !== null ? Math.max(2.0, Math.min(20.0, estNN * 0.7)) : 2.5;
      nmsRadius = spacingVox;
    }
  }

  // O(M) 3D spatial-hash greedy NMS with integer keys
  const markers: VolumeMarker[] = [];
  if (nmsRadius > 0 && candidates.length > 0) {
    const maxCoord = Math.max(numSlices * nmsScale[0], numRows * nmsScale[1], numCols * nmsScale[2], 1);
    const cellSize = Math.max(nmsRadius, maxCoord / 2000);
    const invCell = 1 / cellSize;
    const rSq = nmsRadius * nmsRadius;
    const [sz, sr, sc] = nmsScale;
    const grid = new Map<number, number[]>();
    const packKey = (gs: number, gr: number, gc: number): number =>
      (gs + 4096) * 67108864 + (gr + 4096) * 8192 + (gc + 4096);

    for (let i = 0; i < candidates.length && markers.length < maxAtoms; i++) {
      const cand = candidates[i];
      const gs = Math.floor(cand.slice * sz * invCell);
      const gr = Math.floor(cand.row * sr * invCell);
      const gc = Math.floor(cand.col * sc * invCell);
      let tooClose = false;
      for (let ds = -1; ds <= 1 && !tooClose; ds++) {
        for (let dr = -1; dr <= 1 && !tooClose; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            const bucket = grid.get(packKey(gs + ds, gr + dr, gc + dc));
            if (!bucket) continue;
            for (const keptIdx of bucket) {
              const kept = markers[keptIdx];
              const dds = (cand.slice - kept.slice) * sz;
              const ddr = (cand.row - kept.row) * sr;
              const ddc = (cand.col - kept.col) * sc;
              if (dds * dds + ddr * ddr + ddc * ddc < rSq) {
                tooClose = true;
                break;
              }
            }
            if (tooClose) break;
          }
        }
      }
      if (tooClose) continue;
      const keptIdx = markers.length;
      markers.push({
        slice: Number(cand.slice.toFixed(3)),
        row: Number(cand.row.toFixed(3)),
        col: Number(cand.col.toFixed(3)),
        intensity: cand.intensity,
        color: SPECIES_COLORS[0],
        panel: options.panel,
        source: "auto",
      });
      const key = packKey(gs, gr, gc);
      const bucket = grid.get(key);
      if (bucket) bucket.push(keptIdx);
      else grid.set(key, [keptIdx]);
    }
  } else {
    for (let i = 0; i < Math.min(candidates.length, maxAtoms); i++) {
      const cand = candidates[i];
      markers.push({
        slice: Number(cand.slice.toFixed(3)),
        row: Number(cand.row.toFixed(3)),
        col: Number(cand.col.toFixed(3)),
        intensity: cand.intensity,
        color: SPECIES_COLORS[0],
        panel: options.panel,
        source: "auto",
      });
    }
  }

  if (options.classifySpecies) {
    assignSpecies(markers, options.speciesCount ?? 3);
  }

  const medianNNVox = estimateMedianNearestNeighbor(markers, 200);
  let spacingA: number | null = null;
  if (calibrated) {
    spacingA = estimateMedianNearestNeighbor(markers, 200, [vz, vr, vc]);
  } else if (medianNNVox !== null && options.voxelSizeA && options.voxelSizeA.length >= 3) {
    const positive = [vz, vr, vc].filter((v) => v > 0);
    if (positive.length > 0) {
      spacingA = medianNNVox * (positive.reduce((a, b) => a + b, 0) / positive.length);
    }
  }

  const intensities = markers.map((m) => m.intensity ?? 0).sort((a, b) => a - b);
  const medianIntensity = intensities.length > 0 ? intensities[intensities.length >> 1] : 0;
  const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;

  return {
    markers,
    spacingVox,
    spacingA,
    medianNNVox,
    medianIntensity,
    thresholdUsed,
    elapsedMs,
  };
}
