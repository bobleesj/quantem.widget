import { sliderRange } from "../display/stats";
import { asFloat32, type VolumeArray } from "../format";
import { exportTitleSlug } from "../shared/exportFormat";

// A position in the volume is (row, col) in voxels; x and y are kept for canvas and pointer positions.
export type ImagePoint = { row: number; col: number };

// The display-only depth alignment, px per slice; zero when Align is off.
export type DepthShift = { rowShift: number; colShift: number };
// One panel's fitted alignment in panel_shifts_px_per_slice, px per slice; {} before the panel is fitted.
export type PanelShift = { row?: number; col?: number };

/** The fit Auto shows for `panel` (each page leans its own way), or null before that panel is fitted. */
export function panelFit(shifts: PanelShift[] | undefined, panel: number): DepthShift | null {
  const fit = shifts?.[panel];
  if (!fit || !Number.isFinite(fit.row) || !Number.isFinite(fit.col)) return null;
  return { rowShift: fit.row as number, colShift: fit.col as number };
}

/**
 * How far from where it is shown slice `sliceIndex` is read under the depth alignment, as the slice shader reads it
 * (js/display/volumeSlice.ts sampleAligned): (k - centre) (rowShift, colShift), centre the middle slice. The canvas
 * path subtracts it, clamped to the slice, so Align shows the same picture with or without WebGPU (and in the first
 * paint, before the GPU is ready).
 */
export function depthOffset(sliceIndex: number, numSlices: number, shift: DepthShift): ImagePoint {
  const depth = sliceIndex - (Math.max(numSlices, 1) - 1) / 2;
  return { row: depth * shift.rowShift, col: depth * shift.colShift };
}

// One slice as float32: a view of a float32 volume, a one-slice converted copy of an integer one, or a bilinear copy
// moved by the depth alignment.
export function extractTopSlice(
  volume: VolumeArray,
  numCols: number,
  numRows: number,
  numSlices: number,
  sliceIndex: number,
  shift: DepthShift = { rowShift: 0, colShift: 0 },
): Float32Array {
  if (sliceIndex < 0 || sliceIndex >= numSlices) return new Float32Array(numRows * numCols);
  const offset = depthOffset(sliceIndex, numSlices, shift);
  if (offset.row === 0 && offset.col === 0) {
    const start = sliceIndex * numRows * numCols;
    return asFloat32(volume.subarray(start, start + numRows * numCols));
  }
  const out = new Float32Array(numRows * numCols);
  for (let row = 0; row < numRows; row++) {
    const sourceRow = clampNumber(row - offset.row, 0, numRows - 1);
    for (let col = 0; col < numCols; col++) {
      out[row * numCols + col] = sampleVolumeBilinear(
        volume,
        numCols,
        numRows,
        numSlices,
        sliceIndex,
        clampNumber(col - offset.col, 0, numCols - 1),
        sourceRow,
      );
    }
  }
  return out;
}

export function clampNumber(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function obliqueLineEndpoints(
  numCols: number,
  numRows: number,
  centerCol: number,
  centerRow: number,
  angleDeg: number,
): [ImagePoint, ImagePoint] {
  const theta = (angleDeg * Math.PI) / 180;
  const dirCol = Math.cos(theta);
  const dirRow = Math.sin(theta);
  const candidates: number[] = [];
  const maxCol = Math.max(0, numCols - 1);
  const maxRow = Math.max(0, numRows - 1);
  if (Math.abs(dirCol) > 1e-8) {
    const t0 = (0 - centerCol) / dirCol;
    const row0 = centerRow + t0 * dirRow;
    if (row0 >= 0 && row0 <= maxRow) candidates.push(t0);
    const t1 = (maxCol - centerCol) / dirCol;
    const row1 = centerRow + t1 * dirRow;
    if (row1 >= 0 && row1 <= maxRow) candidates.push(t1);
  }
  if (Math.abs(dirRow) > 1e-8) {
    const t0 = (0 - centerRow) / dirRow;
    const col0 = centerCol + t0 * dirCol;
    if (col0 >= 0 && col0 <= maxCol) candidates.push(t0);
    const t1 = (maxRow - centerRow) / dirRow;
    const col1 = centerCol + t1 * dirCol;
    if (col1 >= 0 && col1 <= maxCol) candidates.push(t1);
  }
  if (candidates.length < 2) {
    return [
      { row: clampNumber(centerRow, 0, maxRow), col: clampNumber(centerCol, 0, maxCol) },
      { row: clampNumber(centerRow, 0, maxRow), col: clampNumber(centerCol, 0, maxCol) },
    ];
  }
  const minT = Math.min(...candidates);
  const maxT = Math.max(...candidates);
  return [
    { row: clampNumber(centerRow + minT * dirRow, 0, maxRow), col: clampNumber(centerCol + minT * dirCol, 0, maxCol) },
    { row: clampNumber(centerRow + maxT * dirRow, 0, maxRow), col: clampNumber(centerCol + maxT * dirCol, 0, maxCol) },
  ];
}

export function obliqueNormal(angleDeg: number): ImagePoint {
  const theta = (angleDeg * Math.PI) / 180;
  return { row: Math.cos(theta), col: -Math.sin(theta) };
}

export function obliqueSegmentOffsetBounds(
  numCols: number,
  numRows: number,
  angleDeg: number,
  start: ImagePoint,
  stop: ImagePoint,
  inset: number = 0,
): [number, number] {
  const normal = obliqueNormal(angleDeg);
  const points = [start, stop];
  const colMin = Math.min(inset, Math.max(0, numCols - 1));
  const rowMin = Math.min(inset, Math.max(0, numRows - 1));
  const colMax = Math.max(colMin, Math.max(1, numCols) - 1 - inset);
  const rowMax = Math.max(rowMin, Math.max(1, numRows) - 1 - inset);
  let minDelta = -Infinity;
  let maxDelta = Infinity;
  for (const point of points) {
    if (Math.abs(normal.col) > 1e-8) {
      const d0 = (colMin - point.col) / normal.col;
      const d1 = (colMax - point.col) / normal.col;
      minDelta = Math.max(minDelta, Math.min(d0, d1));
      maxDelta = Math.min(maxDelta, Math.max(d0, d1));
    }
    if (Math.abs(normal.row) > 1e-8) {
      const d0 = (rowMin - point.row) / normal.row;
      const d1 = (rowMax - point.row) / normal.row;
      minDelta = Math.max(minDelta, Math.min(d0, d1));
      maxDelta = Math.min(maxDelta, Math.max(d0, d1));
    }
  }
  if (!Number.isFinite(minDelta) || !Number.isFinite(maxDelta) || minDelta > maxDelta) return [0, 0];
  return [Math.ceil(minDelta), Math.floor(maxDelta)];
}

export function obliqueCenterOffset(
  numCols: number,
  numRows: number,
  angleDeg: number,
  start: ImagePoint,
  stop: ImagePoint,
): number {
  const normal = obliqueNormal(angleDeg);
  const originCol = (Math.max(1, numCols) - 1) / 2;
  const originRow = (Math.max(1, numRows) - 1) / 2;
  const centerCol = (start.col + stop.col) / 2;
  const centerRow = (start.row + stop.row) / 2;
  return (centerCol - originCol) * normal.col + (centerRow - originRow) * normal.row;
}

export function profilePointFromAny(value: unknown): ImagePoint | null {
  if (!value || typeof value !== "object") return null;
  const record = value as Record<string, unknown>;
  const row = Number(record.row);
  const col = Number(record.col);
  if (!Number.isFinite(row) || !Number.isFinite(col)) return null;
  return { row, col };
}

export function profileLinePayload(start: ImagePoint, stop: ImagePoint): ImagePoint[] {
  return [
    { row: start.row, col: start.col },
    { row: stop.row, col: stop.col },
  ];
}

export function clampPointToImage(point: ImagePoint, numCols: number, numRows: number, inset: number = 0): ImagePoint {
  const colInset = Math.min(inset, Math.max(0, numCols - 1) / 2);
  const rowInset = Math.min(inset, Math.max(0, numRows - 1) / 2);
  return {
    row: clampNumber(point.row, rowInset, Math.max(rowInset, Math.max(0, numRows - 1) - rowInset)),
    col: clampNumber(point.col, colInset, Math.max(colInset, Math.max(0, numCols - 1) - colInset)),
  };
}

export function translateSegmentInsideImage(
  start: ImagePoint,
  stop: ImagePoint,
  colDeltaRaw: number,
  rowDeltaRaw: number,
  numCols: number,
  numRows: number,
  inset: number = 0,
): { start: ImagePoint; stop: ImagePoint } {
  const colMin = Math.min(inset, Math.max(0, numCols - 1));
  const rowMin = Math.min(inset, Math.max(0, numRows - 1));
  const colMax = Math.max(colMin, Math.max(1, numCols) - 1 - inset);
  const rowMax = Math.max(rowMin, Math.max(1, numRows) - 1 - inset);
  const colDeltaMin = Math.max(colMin - start.col, colMin - stop.col);
  const colDeltaMax = Math.min(colMax - start.col, colMax - stop.col);
  const rowDeltaMin = Math.max(rowMin - start.row, rowMin - stop.row);
  const rowDeltaMax = Math.min(rowMax - start.row, rowMax - stop.row);
  const colDelta = clampNumber(colDeltaRaw, colDeltaMin, colDeltaMax);
  const rowDelta = clampNumber(rowDeltaRaw, rowDeltaMin, rowDeltaMax);
  return {
    start: { row: start.row + rowDelta, col: start.col + colDelta },
    stop: { row: stop.row + rowDelta, col: stop.col + colDelta },
  };
}

export function segmentWidth(start: ImagePoint, stop: ImagePoint): number {
  return Math.max(1, Math.ceil(Math.hypot(stop.col - start.col, stop.row - start.row)) + 1);
}

export function sampleVolumeBilinear(
  volume: VolumeArray,
  numCols: number,
  numRows: number,
  numSlices: number,
  sliceIndex: number,
  col: number,
  row: number,
): number {
  if (sliceIndex < 0 || sliceIndex >= numSlices || col < 0 || row < 0 || col > numCols - 1 || row > numRows - 1) {
    return Number.NaN;
  }
  const col0 = Math.floor(col);
  const row0 = Math.floor(row);
  const col1 = Math.min(numCols - 1, col0 + 1);
  const row1 = Math.min(numRows - 1, row0 + 1);
  const colFrac = col - col0;
  const rowFrac = row - row0;
  const base = sliceIndex * numRows * numCols;
  const v00 = volume[base + row0 * numCols + col0];
  const v10 = volume[base + row0 * numCols + col1];
  const v01 = volume[base + row1 * numCols + col0];
  const v11 = volume[base + row1 * numCols + col1];
  return (
    (v00 * (1 - colFrac) + v10 * colFrac) * (1 - rowFrac) +
    (v01 * (1 - colFrac) + v11 * colFrac) * rowFrac
  );
}

export function extractOblique(
  volume: VolumeArray,
  numCols: number,
  numRows: number,
  numSlices: number,
  start: ImagePoint,
  stop: ImagePoint,
  shift: DepthShift = { rowShift: 0, colShift: 0 },
): Float32Array {
  const width = segmentWidth(start, stop);
  const out = new Float32Array(numSlices * width);
  const denom = Math.max(1, width - 1);
  for (let sliceIndex = 0; sliceIndex < numSlices; sliceIndex++) {
    const offset = depthOffset(sliceIndex, numSlices, shift);
    for (let panelCol = 0; panelCol < width; panelCol++) {
      const t = panelCol / denom;
      const col = clampNumber(start.col + (stop.col - start.col) * t - offset.col, 0, numCols - 1);
      const row = clampNumber(start.row + (stop.row - start.row) * t - offset.row, 0, numRows - 1);
      const value = sampleVolumeBilinear(volume, numCols, numRows, numSlices, sliceIndex, col, row);
      out[sliceIndex * width + panelCol] = Number.isFinite(value) ? value : 0;
    }
  }
  return out;
}

export function makeExportFilename(
  title: string,
  numSlices: number,
  numRows: number,
  numCols: number,
  encoding: "full" | "uint8",
): string {
  const slug = exportTitleSlug(title, "show3dslices");
  const suffix = encoding === "uint8" ? "quantized" : "exact";
  return `${slug}_${numSlices}x${numRows}x${numCols}_${suffix}.html`;
}

export function maybeFlip(data: Float32Array, flip: boolean): Float32Array {
  if (!flip) return data;
  const out = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = -data[i];
  return out;
}

/**
 * The contrast window every slice is painted with, on WebGPU and on Canvas2D:
 * the image_vmin_pct to image_vmax_pct share of the stack-wide display range
 * ([vmin, vmax] when given; otherwise Auto snaps the percentiles to the
 * volume's 2/98 percentiles), negated when the display is flipped. One window
 * for the whole volume keeps contrast fixed while scrubbing and makes both
 * render paths pick the same LUT entry.
 */
export function volumeDisplayWindow(
  range: { min: number; max: number },
  vminPct: number,
  vmaxPct: number,
  flip: boolean,
): { vmin: number; vmax: number } {
  const window =
    vminPct > 0 || vmaxPct < 100 ? sliderRange(range.min, range.max, vminPct, vmaxPct) : { vmin: range.min, vmax: range.max };
  return flip ? { vmin: -window.vmax, vmax: -window.vmin } : window;
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.trunc(a));
  let y = Math.abs(Math.trunc(b));
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x || 1;
}

export function makeHistogramSample(data: VolumeArray | null, target = 65_536, numCols = 0): Float32Array | null {
  if (!data || data.length === 0) return null;
  if (data.length <= target) return asFloat32(data);
  let stride = Math.max(1, Math.ceil(data.length / target));
  const cols = Math.floor(numCols);
  if (cols > 1) {
    while (stride < data.length && gcd(stride, cols) > 1) stride += 1;
  }
  const out = new Float32Array(Math.ceil(data.length / stride));
  for (let src = 0, dst = 0; src < data.length; src += stride, dst++) out[dst] = data[src];
  return out;
}

export function buildHistogramBins256(sample: Float32Array, min: number, max: number): number[] {
  const bins256 = new Array<number>(256).fill(0);
  if (!Number.isFinite(min) || !Number.isFinite(max) || sample.length === 0) return bins256;
  if (!(max > min)) {
    for (let i = 0; i < sample.length; i++) {
      if (Number.isFinite(sample[i])) {
        bins256[128] = 1;
        break;
      }
    }
    return bins256;
  }
  const invSpan = 256 / (max - min);
  let maxCount = 0;
  for (let i = 0; i < sample.length; i++) {
    const value = sample[i];
    if (!Number.isFinite(value) || value < min || value > max) continue;
    const bin = Math.min(255, Math.max(0, Math.floor((value - min) * invSpan)));
    const count = (bins256[bin] += 1);
    if (count > maxCount) maxCount = count;
  }
  if (maxCount > 0) {
    for (let i = 0; i < 256; i++) bins256[i] /= maxCount;
  }
  return bins256;
}
