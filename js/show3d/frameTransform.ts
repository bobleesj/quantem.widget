/**
 * Moving-average width as an integer in [1, 15], the avg slider range. A
 * missing or non-finite value means no averaging, so the cache keys and the
 * averaged frames always agree on one width.
 */
export function normalizedAverageWindow(value: unknown): number {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return 1;
  return Math.max(1, Math.min(15, Math.round(parsed)));
}

/**
 * True when the shown frame is not the raw stack frame: the embedded stack holds
 * raw frames, so the browser applies the frame difference and the moving average.
 */
export function requiresClientFrameTransform({
  diffMode,
  avgWindow,
}: {
  diffMode: string;
  avgWindow: unknown;
}): boolean {
  return normalizedAverageWindow(avgWindow) > 1 || diffMode !== "off";
}

/** Cache identity for an asynchronously browser-filtered live frame. */
export function browserFilterCacheKey({
  frameIndex,
  frameSeq,
  mode,
  sigma,
  bin,
  avgWindow,
  diffMode,
  panels = 1,
}: {
  frameIndex: number;
  frameSeq: number;
  mode: string;
  sigma: number;
  bin: number;
  avgWindow: unknown;
  diffMode: string;
  panels?: number;
}): string {
  return `${Math.round(frameIndex)}:${frameSeq}:${mode}:${sigma}:${bin}:${normalizedAverageWindow(avgWindow)}:${diffMode}:${Math.max(1, Math.round(panels))}`;
}

/** Show3D's centered, full-width window; edges slide inward without wrapping. */
export function temporalAverageFrameIndices(frameIndex: number, count: number, windowSize: number): number[] {
  const frameCount = Math.max(1, Math.round(count || 1));
  const windowLength = Math.min(frameCount, normalizedAverageWindow(windowSize));
  const center = Math.max(0, Math.min(frameCount - 1, Math.round(frameIndex)));
  const start = Math.max(0, Math.min(frameCount - windowLength, center - Math.floor(windowLength / 2)));
  return Array.from({length: windowLength}, (_, offset) => start + offset);
}

/** Apply Show3D diff mode and centered moving average row-wise to a raw kymograph (`nRows x rowLen`). */
export function transformKymoRows(
  rawData: Float32Array,
  nRows: number,
  rowLen: number,
  options: { diffMode: string; avgWindow: unknown },
): Float32Array {
  const expected = nRows * rowLen;
  if (nRows < 1 || rowLen < 1 || rawData.length < expected) return rawData;
  const diffMode = options.diffMode === "previous" || options.diffMode === "first" ? options.diffMode : "off";
  const avgWindow = normalizedAverageWindow(options.avgWindow);
  if (diffMode === "off" && avgWindow <= 1) return rawData;
  const diffed = new Float32Array(expected);
  if (diffMode === "previous") {
    for (let r = 1; r < nRows; r++) {
      const dstOff = r * rowLen;
      const prevOff = (r - 1) * rowLen;
      for (let c = 0; c < rowLen; c++) diffed[dstOff + c] = rawData[dstOff + c] - rawData[prevOff + c];
    }
  } else if (diffMode === "first") {
    for (let r = 1; r < nRows; r++) {
      const dstOff = r * rowLen;
      for (let c = 0; c < rowLen; c++) diffed[dstOff + c] = rawData[dstOff + c] - rawData[c];
    }
  } else {
    diffed.set(rawData.subarray(0, expected));
  }
  if (avgWindow <= 1) return diffed;
  const averaged = new Float32Array(expected);
  for (let r = 0; r < nRows; r++) {
    const indices = temporalAverageFrameIndices(r, nRows, avgWindow);
    const dstOff = r * rowLen;
    const inv = 1 / indices.length;
    for (let j = 0; j < indices.length; j++) {
      const srcOff = indices[j] * rowLen;
      for (let c = 0; c < rowLen; c++) averaged[dstOff + c] += diffed[srcOff + c] * inv;
    }
  }
  return averaged;
}
