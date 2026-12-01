/**
 * Shared volume unpacking (raw typed arrays & quantized uint8 offline packs)
 * and MUI Switch slot accessibility helper used by Show3DSlices and Show3DVolume.
 */
import { extractBytes, extractVolumeArray, type VolumeArray } from "../format";
import { dequantizeUint8 } from "../display/quantization";

/**
 * MUI 7 Switch drops `inputProps`, so accessible `role="switch"` and `aria-label`
 * go through `slotProps={switchInputSlot(...)}`.
 */
export function switchInputSlot(ariaLabel: string) {
  return { input: { role: "switch", "aria-label": ariaLabel } };
}

/**
 * Decode a raw or offline-quantized 3D/4D volume buffer without copying
 * unquantized typed arrays. Supports optional per-panel offline bounds.
 */
export function extractVolume(
  dataView: DataView | ArrayBuffer | Uint8Array,
  dtype: string,
  offline: boolean,
  offlineMin: number,
  offlineMax: number,
  numCols: number,
  numRows: number,
  numSlices: number,
  panelCount = 1,
  offlineMins?: readonly number[],
  offlineMaxs?: readonly number[],
): VolumeArray | null {
  const panels = Math.max(1, Math.floor(panelCount || 1));
  const stride = Math.max(0, Math.floor(numCols) * Math.floor(numRows) * Math.floor(numSlices));
  const count = stride * panels;
  if (count === 0) return null;
  if (!offline) return extractVolumeArray(dataView, dtype, count);
  const bytes = extractBytes(dataView);
  if (bytes.length === 0) return null;
  const out = new Float32Array(count);
  const fallbackLo = Number.isFinite(offlineMin) ? offlineMin : 0;
  const fallbackHi = Number.isFinite(offlineMax) ? offlineMax : fallbackLo;
  for (let p = 0; p < panels; p++) {
    const start = p * stride;
    if (start >= bytes.length) {
      const lo = Number.isFinite(offlineMins?.[p]) ? (offlineMins?.[p] as number) : fallbackLo;
      out.fill(lo, start, start + stride);
      continue;
    }
    const end = Math.min(bytes.length, start + stride);
    const rawLo = offlineMins?.[p];
    const rawHi = offlineMaxs?.[p];
    const lo = rawLo !== undefined && Number.isFinite(rawLo) ? rawLo : fallbackLo;
    const hi = rawHi !== undefined && Number.isFinite(rawHi) ? rawHi : fallbackHi;
    dequantizeUint8(bytes.subarray(start, end), lo, hi, out.subarray(start, end));
    if (end < start + stride) out.fill(lo, end, start + stride);
  }
  return out;
}
