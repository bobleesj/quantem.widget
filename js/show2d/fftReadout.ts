/**
 * Pure FFT coordinate, sub-pixel reciprocal readout, and GPU histogram helpers for Show2D.
 */

import { nextPow2, reciprocalCoordinatesFromShiftedOffset } from "../display/fft";
import type { FftRangeHistResult } from "../display/fftDisplay";

export type FftClickReadoutResult = {
  distPx: number;
  spatialFreq: number | null;
  dSpacing: number | null;
};

/**
 * Convert client pointer coordinates to canvas backing pixel coordinates, accounting
 * for CSS scaling between `rect.width`/`rect.height` and `canvasWidth`/`canvasHeight`.
 */
export function scaleCanvasPointerPoint(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  canvasWidth: number,
  canvasHeight: number,
): { x: number; y: number } {
  const safeRectW = rect.width > 0 ? rect.width : canvasWidth;
  const safeRectH = rect.height > 0 ? rect.height : canvasHeight;
  const scaleX = safeRectW > 0 ? canvasWidth / safeRectW : 1;
  const scaleY = safeRectH > 0 ? canvasHeight / safeRectH : 1;
  return {
    x: (clientX - rect.left) * scaleX,
    y: (clientY - rect.top) * scaleY,
  };
}

/**
 * Convert a CSS-space pointer delta to canvas backing pixel delta.
 */
export function scaleCanvasPointerDelta(
  dxCss: number,
  dyCss: number,
  rect: { width: number; height: number },
  canvasWidth: number,
  canvasHeight: number,
): { dx: number; dy: number } {
  const scaleX = rect.width > 0 ? canvasWidth / rect.width : 1;
  const scaleY = rect.height > 0 ? canvasHeight / rect.height : 1;
  return {
    dx: dxCss * scaleX,
    dy: dyCss * scaleY,
  };
}

/**
 * Map a pointer event location on the FFT canvas (CSS pixels inside `rect`) to
 * shifted FFT pixel coordinates `[0, fftW) x [0, fftH)` with CSS scaling applied.
 */
export function fftScreenToImageCoords(params: {
  clientX: number;
  clientY: number;
  rect: { left: number; top: number; width: number; height: number };
  canvasWidth: number;
  canvasHeight: number;
  fftWidth: number;
  fftHeight: number;
  fftZoom: number;
  fftPanX: number;
  fftPanY: number;
}): { col: number; row: number } | null {
  const {
    clientX,
    clientY,
    rect,
    canvasWidth,
    canvasHeight,
    fftWidth,
    fftHeight,
    fftZoom,
    fftPanX,
    fftPanY,
  } = params;
  if (canvasWidth <= 0 || canvasHeight <= 0 || fftWidth <= 0 || fftHeight <= 0 || fftZoom <= 0) {
    return null;
  }
  const { x: mouseX, y: mouseY } = scaleCanvasPointerPoint(clientX, clientY, rect, canvasWidth, canvasHeight);
  const centerOffsetX = (canvasWidth - canvasWidth * fftZoom) / 2 + fftPanX;
  const centerOffsetY = (canvasHeight - canvasHeight * fftZoom) / 2 + fftPanY;
  const col = ((mouseX - centerOffsetX) / fftZoom) / canvasWidth * fftWidth;
  const row = ((mouseY - centerOffsetY) / fftZoom) / canvasHeight * fftHeight;
  if (col >= 0 && col < fftWidth && row >= 0 && row < fftHeight) {
    return { col, row };
  }
  return null;
}

/**
 * Compute reciprocal-space readout at a (possibly sub-pixel 3x3 centroid) FFT pixel
 * coordinate without rounding row/col to integers.
 */
export function computeSubpixelFftClickReadout(
  row: number,
  col: number,
  height: number,
  width: number,
  pixelSize: number,
): FftClickReadoutResult | null {
  const halfW = Math.floor(width / 2);
  const halfH = Math.floor(height / 2);
  const deltaCol = col - halfW;
  const deltaRow = row - halfH;
  const distPx = Math.hypot(deltaCol, deltaRow);
  if (distPx < 1) return null;
  let spatialFreq: number | null = null;
  let dSpacing: number | null = null;
  if (pixelSize > 0) {
    ({ spatialFrequency: spatialFreq, dSpacing } = reciprocalCoordinatesFromShiftedOffset(
      row - halfH,
      col - halfW,
      nextPow2(height),
      nextPow2(width),
      pixelSize,
      pixelSize,
    ));
  }
  return { distPx, spatialFreq, dSpacing };
}

/**
 * Map a 1024-bin `[rawMin, rawMax]` GPU histogram readout onto 256 normalized bins
 * spanning `[displayMin, displayMax]` and derive approximate `[mean, min, max, std]`
 * stats for the FFT stats bar without reading back full float buffers.
 */
export function resampleFftRangeAndHist(
  result: FftRangeHistResult,
  targetBins = 256,
): {
  bins: number[];
  range: { min: number; max: number };
  stats: [number, number, number, number];
} {
  const displayMin = Number.isFinite(result.displayMin) ? result.displayMin : 0;
  const displayMax = Number.isFinite(result.displayMax) ? result.displayMax : displayMin;
  const rawMin = Number.isFinite(result.rawMin) ? result.rawMin : displayMin;
  const rawMax = Number.isFinite(result.rawMax) ? result.rawMax : displayMax;
  const out = new Array<number>(targetBins).fill(0);
  const src = result.bins;
  const srcCount = src.length;
  const rawSpan = rawMax - rawMin;
  const dispSpan = displayMax - displayMin;

  let totalWeight = 0;
  let weightedSum = 0;
  let weightedSqSum = 0;
  if (srcCount > 0 && rawSpan > 0) {
    for (let i = 0; i < srcCount; i++) {
      const count = src[i];
      if (count === 0) continue;
      const centerVal = rawMin + ((i + 0.5) / srcCount) * rawSpan;
      totalWeight += count;
      weightedSum += count * centerVal;
      weightedSqSum += count * centerVal * centerVal;
      if (dispSpan > 0) {
        const t = (centerVal - displayMin) / dispSpan;
        if (t >= 0 && t <= 1) {
          const dstIdx = Math.min(targetBins - 1, Math.max(0, Math.floor(t * targetBins)));
          out[dstIdx] += count;
        }
      }
    }
  } else if (targetBins > 0) {
    out[0] = 1;
  }

  let peak = 0;
  for (let i = 0; i < targetBins; i++) {
    if (out[i] > peak) peak = out[i];
  }
  if (peak > 0) {
    for (let i = 0; i < targetBins; i++) out[i] /= peak;
  }

  const mean = totalWeight > 0 ? weightedSum / totalWeight : displayMin;
  const variance = totalWeight > 0 ? Math.max(0, weightedSqSum / totalWeight - mean * mean) : 0;
  const std = Math.sqrt(variance);
  return {
    bins: out,
    range: { min: displayMin, max: displayMax },
    stats: [mean, displayMin, displayMax, std],
  };
}
