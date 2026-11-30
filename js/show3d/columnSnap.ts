export type ColumnPeak = { row: number; col: number; strength: number };
export type ColumnSnapPolarity = "bright" | "dark";
export type ColumnSnapSource = "frame" | "mean";

export interface ColumnDetectOptions {
  polarity?: ColumnSnapPolarity;
  sensitivity?: number;
  minSpacingPx?: number | "auto";
  maxColumns?: number;
}

export interface ColumnDetectResult {
  columns: ColumnPeak[];
  spacingPx: number;
}

function makeGaussianKernel1D(sigma: number): Float32Array {
  const s = Math.max(0.4, sigma);
  const radius = Math.max(1, Math.min(64, Math.ceil(s * 2.5)));
  const kernel = new Float32Array(radius * 2 + 1);
  const inv2Sigma2 = 1 / (2 * s * s);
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

export function blurSeparable(
  src: Float32Array,
  width: number,
  height: number,
  sigma: number,
  out?: Float32Array,
  scratch?: Float32Array,
): Float32Array {
  const total = width * height;
  const dst = out && out.length >= total ? out : new Float32Array(total);
  if (total === 0) return dst;
  const tmp = scratch && scratch.length >= total ? scratch : new Float32Array(total);
  const kernel = makeGaussianKernel1D(sigma);
  const radius = (kernel.length - 1) >> 1;

  // Horizontal pass
  for (let r = 0; r < height; r++) {
    const rowOff = r * width;
    for (let c = 0; c < width; c++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        let cc = c + k;
        if (cc < 0) cc = 0;
        else if (cc >= width) cc = width - 1;
        acc += src[rowOff + cc] * kernel[k + radius];
      }
      tmp[rowOff + c] = acc;
    }
  }

  // Vertical pass
  for (let r = 0; r < height; r++) {
    const rowOff = r * width;
    for (let c = 0; c < width; c++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        let rr = r + k;
        if (rr < 0) rr = 0;
        else if (rr >= height) rr = height - 1;
        acc += tmp[rr * width + c] * kernel[k + radius];
      }
      dst[rowOff + c] = acc;
    }
  }
  return dst;
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.trunc(a));
  let y = Math.abs(Math.trunc(b));
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

function isPrime(n: number): boolean {
  if (n < 2) return false;
  if (n === 2) return true;
  if (n % 2 === 0) return false;
  for (let d = 3; d * d <= n; d += 2) {
    if (n % d === 0) return false;
  }
  return true;
}

function nextPrime(minVal: number, coprimeTo = 1, avoidValue = 0): number {
  let p = Math.max(2, Math.trunc(minVal));
  while (true) {
    if (isPrime(p) && p !== avoidValue && (coprimeTo <= 1 || gcd(p, coprimeTo) === 1)) {
      return p;
    }
    p++;
  }
}

function sampleRobustStats(arr: Float32Array, width: number, length: number, maxSamples = 8192): { median: number; mad: number; p999: number } {
  const w = Math.max(1, Math.trunc(width));
  const total = Math.min(arr.length, length);
  const height = Math.max(1, Math.floor(total / w));
  const samples: number[] = [];
  if (total <= maxSamples) {
    for (let i = 0; i < total; i++) {
      const v = arr[i];
      if (Number.isFinite(v)) samples.push(v);
    }
  } else {
    const ratio = total / Math.max(1, maxSamples);
    const stepC = w <= 2
      ? 1
      : nextPrime(Math.min(Math.max(2, w - 1), Math.max(2, Math.floor(Math.sqrt(ratio)))), w);
    let stepR = nextPrime(Math.max(2, Math.ceil(ratio / stepC)), 1, stepC);
    while (stepC < w && Math.ceil(height / stepR) * Math.ceil(w / stepC) > maxSamples) {
      stepR = nextPrime(stepR + 1, 1, stepC);
    }
    for (let r = 0, rowIdx = 0; r < height; r += stepR, rowIdx++) {
      const rowOff = r * w;
      const cStart = stepC > 1 ? (rowIdx * stepR) % stepC : 0;
      for (let c = cStart; c < w; c += stepC) {
        const v = arr[rowOff + c];
        if (Number.isFinite(v)) samples.push(v);
      }
    }
  }
  if (samples.length === 0) return { median: 0, mad: 0, p999: 0 };
  samples.sort((a, b) => a - b);
  const n = samples.length;
  const median = samples[n >> 1];
  const p999 = samples[Math.min(n - 1, Math.floor(n * 0.999))];
  const absDev = new Float32Array(n);
  for (let i = 0; i < n; i++) absDev[i] = Math.abs(samples[i] - median);
  absDev.sort();
  const mad = 1.4826 * absDev[n >> 1];
  return { median, mad, p999 };
}

function estimateSpacingPx(signal: Float32Array, width: number, height: number): number {
  const cropW = Math.min(width, 256);
  const cropH = Math.min(height, 256);
  if (cropW < 10 || cropH < 10) return 8;

  const r0 = (height - cropH) >> 1;
  const c0 = (width - cropW) >> 1;
  const crop = new Float32Array(cropW * cropH);
  for (let r = 0; r < cropH; r++) {
    const srcOff = (r0 + r) * width + c0;
    const dstOff = r * cropW;
    for (let c = 0; c < cropW; c++) crop[dstOff + c] = signal[srcOff + c];
  }

  const scratch = new Float32Array(cropW * cropH);
  const b1 = blurSeparable(crop, cropW, cropH, 1.2, undefined, scratch);
  const b2 = blurSeparable(crop, cropW, cropH, 8.0, undefined, scratch);
  const dog = new Float32Array(cropW * cropH);
  for (let i = 0; i < dog.length; i++) dog[i] = b1[i] - b2[i];

  const { median, mad, p999 } = sampleRobustStats(dog, cropW, dog.length, 4096);
  const thresh = median + Math.max(2.5 * mad, 0.25 * Math.max(0, p999 - median));

  const candidates: ColumnPeak[] = [];
  for (let r = 2; r < cropH - 2; r++) {
    const off = r * cropW;
    for (let c = 2; c < cropW - 2; c++) {
      const idx = off + c;
      const v = dog[idx];
      if (v <= thresh) continue;
      if (
        v > dog[idx - cropW - 1] && v > dog[idx - cropW] && v > dog[idx - cropW + 1] &&
        v > dog[idx - 1] && v > dog[idx + 1] &&
        v > dog[idx + cropW - 1] && v > dog[idx + cropW] && v > dog[idx + cropW + 1]
      ) {
        candidates.push({ row: r, col: c, strength: v });
      }
    }
  }
  if (candidates.length < 4) return 8;
  candidates.sort((a, b) => b.strength - a.strength);
  // Apply 3 px spatial NMS before nearest-neighbor distances so noise ripples don't collapse spacingPx to 4.
  const top: ColumnPeak[] = [];
  for (let i = 0; i < candidates.length && top.length < 150; i++) {
    const cand = candidates[i];
    let suppressed = false;
    for (let k = 0; k < top.length; k++) {
      const dr = cand.row - top[k].row;
      const dc = cand.col - top[k].col;
      if (dr * dr + dc * dc < 9) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) top.push(cand);
  }
  if (top.length < 4) return 8;
  const nnDists: number[] = [];
  for (let i = 0; i < top.length; i++) {
    let bestD2 = Infinity;
    const pi = top[i];
    for (let j = 0; j < top.length; j++) {
      if (i === j) continue;
      const dr = pi.row - top[j].row;
      const dc = pi.col - top[j].col;
      const d2 = dr * dr + dc * dc;
      if (d2 >= 9 && d2 < bestD2) bestD2 = d2;
    }
    if (Number.isFinite(bestD2)) nnDists.push(Math.sqrt(bestD2));
  }
  if (nnDists.length < 3) return 8;
  nnDists.sort((a, b) => a - b);
  const dNn = nnDists[nnDists.length >> 1];
  return Math.max(4, Math.min(48, Math.round(dNn * 0.65)));
}

/** Detect atomic column peaks in a 2D image via separable Difference-of-Gaussians,
 *  spatial-grid NMS, and 1D quadratic sub-pixel refinement.
 */
export function detectColumns(
  data: Float32Array,
  width: number,
  height: number,
  options: ColumnDetectOptions = {},
): ColumnDetectResult {
  if (width < 6 || height < 6 || data.length < width * height) {
    return { columns: [], spacingPx: 8 };
  }
  const polarity = options.polarity ?? "bright";
  const sensitivity = Math.max(0.05, Math.min(0.98, options.sensitivity ?? 0.5));
  const maxColumns = Math.max(1, Math.round(options.maxColumns ?? 2000));

  const total = width * height;
  const signal = new Float32Array(total);
  const sign = polarity === "dark" ? -1 : 1;
  let finiteFallback = 0;
  let finiteCount = 0;
  for (let i = 0; i < total; i++) {
    const v = data[i];
    if (Number.isFinite(v)) {
      finiteFallback += v;
      finiteCount++;
    }
  }
  const meanFill = finiteCount > 0 ? (finiteFallback / finiteCount) * sign : 0;
  for (let i = 0; i < total; i++) {
    const v = data[i];
    signal[i] = Number.isFinite(v) ? v * sign : meanFill;
  }

  const spacingPx = typeof options.minSpacingPx === "number" && Number.isFinite(options.minSpacingPx)
    ? Math.max(3, Math.min(64, Math.round(options.minSpacingPx)))
    : estimateSpacingPx(signal, width, height);

  const sigma1 = Math.max(1.0, spacingPx * 0.22);
  const sigma2 = Math.max(3.5, spacingPx * 0.85);
  const scratch = new Float32Array(total);
  const b1 = blurSeparable(signal, width, height, sigma1, undefined, scratch);
  const b2 = blurSeparable(signal, width, height, sigma2, undefined, scratch);
  const dog = new Float32Array(total);
  for (let i = 0; i < total; i++) dog[i] = b1[i] - b2[i];

  const { median, mad, p999 } = sampleRobustStats(dog, width, total, 8192);
  // Higher sensitivity -> lower sigma & relative threshold so faint thin-edge columns appear.
  const kSigma = 6.0 - sensitivity * 4.5;
  const relFrac = Math.max(0.03, 0.44 * Math.pow(1 - sensitivity, 1.35));
  const threshold = median + Math.max(kSigma * mad, relFrac * Math.max(0, p999 - median));

  const margin = 2;
  const candidates: { row: number; col: number; strength: number }[] = [];
  for (let r = margin; r < height - margin; r++) {
    const rowOff = r * width;
    for (let c = margin; c < width - margin; c++) {
      const idx = rowOff + c;
      const v = dog[idx];
      if (v <= threshold) continue;
      if (
        v >= dog[idx - width - 1] && v >= dog[idx - width] && v >= dog[idx - width + 1] &&
        v >= dog[idx - 1] && v > dog[idx + 1] &&
        v >= dog[idx + width - 1] && v >= dog[idx + width] && v >= dog[idx + width + 1]
      ) {
        candidates.push({ row: r, col: c, strength: v });
      }
    }
  }

  if (candidates.length === 0) return { columns: [], spacingPx };
  candidates.sort((a, b) => b.strength - a.strength);

  // Spatial-hash non-maximum suppression
  const cellSize = Math.max(1, spacingPx);
  const gridCols = Math.ceil(width / cellSize);
  const grid = new Map<number, ColumnPeak[]>();
  const r2Limit = spacingPx * spacingPx;
  const columns: ColumnPeak[] = [];

  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    const r = cand.row;
    const c = cand.col;
    const idx = r * width + c;

    // 1D quadratic sub-pixel refinement on DoG (invariant to slow background gradients)
    const vC = dog[idx];
    const vUp = dog[idx - width];
    const vDn = dog[idx + width];
    const denomR = vUp - 2 * vC + vDn;
    const dr = denomR < -1e-12 ? Math.max(-0.5, Math.min(0.5, 0.5 * (vUp - vDn) / denomR)) : 0;

    const vL = dog[idx - 1];
    const vR = dog[idx + 1];
    const denomC = vL - 2 * vC + vR;
    const dc = denomC < -1e-12 ? Math.max(-0.5, Math.min(0.5, 0.5 * (vL - vR) / denomC)) : 0;

    const refRow = r + dr;
    const refCol = c + dc;
    const gr = Math.floor(refRow / cellSize);
    const gc = Math.floor(refCol / cellSize);

    let suppressed = false;
    for (let rr = gr - 1; rr <= gr + 1 && !suppressed; rr++) {
      if (rr < 0) continue;
      for (let cc = gc - 1; cc <= gc + 1; cc++) {
        if (cc < 0 || cc >= gridCols) continue;
        const bucket = grid.get(rr * gridCols + cc);
        if (!bucket) continue;
        for (let k = 0; k < bucket.length; k++) {
          const existing = bucket[k];
          const dr2 = refRow - existing.row;
          const dc2 = refCol - existing.col;
          if (dr2 * dr2 + dc2 * dc2 < r2Limit) {
            suppressed = true;
            break;
          }
        }
        if (suppressed) break;
      }
    }
    if (suppressed) continue;

    const peak: ColumnPeak = { row: refRow, col: refCol, strength: cand.strength };
    columns.push(peak);
    const key = gr * gridCols + gc;
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(peak);
    if (columns.length >= maxColumns) break;
  }

  return { columns, spacingPx };
}

export function nearestColumn(
  columns: readonly ColumnPeak[],
  row: number,
  col: number,
  maxRadiusPx: number,
): (ColumnPeak & { index: number; dist: number }) | null {
  if (!columns.length || maxRadiusPx <= 0) return null;
  const maxR2 = maxRadiusPx * maxRadiusPx;
  let bestIdx = -1;
  let bestD2 = maxR2;
  for (let i = 0; i < columns.length; i++) {
    const p = columns[i];
    const dr = p.row - row;
    const dc = p.col - col;
    const d2 = dr * dr + dc * dc;
    if (d2 <= bestD2) {
      bestD2 = d2;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return null;
  const best = columns[bestIdx];
  return { ...best, index: bestIdx, dist: Math.sqrt(bestD2) };
}

export function snapProfilePoint(
  pt: { row: number; col: number },
  columns: readonly ColumnPeak[],
  maxRadiusPx: number,
): { point: { row: number; col: number }; snappedIndex: number | null } {
  const hit = nearestColumn(columns, pt.row, pt.col, maxRadiusPx);
  if (!hit) return { point: pt, snappedIndex: null };
  return {
    point: { row: Math.round(hit.row * 100) / 100, col: Math.round(hit.col * 100) / 100 },
    snappedIndex: hit.index,
  };
}

export function snapProfilePoints(
  points: readonly { row: number; col: number }[],
  columns: readonly ColumnPeak[],
  maxRadiusPx: number,
): { points: { row: number; col: number }[]; snapped: boolean } {
  let snapped = false;
  const next = points.map((pt) => {
    const res = snapProfilePoint(pt, columns, maxRadiusPx);
    if (res.snappedIndex !== null) snapped = true;
    return res.point;
  });
  return { points: next, snapped };
}

/** Average evenly spaced frames across a stack (capped at 64 frames for responsiveness). */
export function computeStackMeanFrame(
  getFrame: (idx: number) => Float32Array | null,
  nSlices: number,
  width: number,
  height: number,
  isRgb: boolean,
): Float32Array | null {
  const count = Math.max(1, Math.round(nSlices || 1));
  const pixels = width * height;
  if (pixels <= 0) return null;
  const samples = Math.min(count, 64);
  const accum = new Float32Array(pixels);
  let used = 0;
  for (let s = 0; s < samples; s++) {
    const idx = samples === count ? s : Math.min(count - 1, Math.round((s * (count - 1)) / Math.max(1, samples - 1)));
    const raw = getFrame(idx);
    if (!raw) continue;
    if (isRgb && raw.length >= pixels * 3) {
      for (let i = 0; i < pixels; i++) {
        const p = i * 3;
        accum[i] += 0.2126 * raw[p] + 0.7152 * raw[p + 1] + 0.0722 * raw[p + 2];
      }
      used++;
    } else if (raw.length >= pixels) {
      for (let i = 0; i < pixels; i++) accum[i] += raw[i];
      used++;
    }
  }
  if (used === 0) return null;
  const inv = 1 / used;
  for (let i = 0; i < pixels; i++) accum[i] *= inv;
  return accum;
}
