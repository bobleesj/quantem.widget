/**
 * Return a copy of `mag` with the central DC region (`hypot(r - cy, c - cx) < exclusionRadiusPx`)
 * zeroed so subpixel peak snapping near the center cannot latch onto the DC spike.
 */
export function buildDcMaskedMagnitude(
  mag: Float32Array,
  width: number,
  height: number,
  exclusionRadiusPx: number = 1.5,
): Float32Array {
  const masked = mag.slice();
  if (width <= 0 || height <= 0 || exclusionRadiusPx <= 0) return masked;
  const cy = Math.floor(height / 2);
  const cx = Math.floor(width / 2);
  const rCeil = Math.ceil(exclusionRadiusPx);
  const r2 = exclusionRadiusPx * exclusionRadiusPx;
  const r0 = Math.max(0, cy - rCeil);
  const r1 = Math.min(height - 1, cy + rCeil);
  const c0 = Math.max(0, cx - rCeil);
  const c1 = Math.min(width - 1, cx + rCeil);
  for (let r = r0; r <= r1; r++) {
    const dy = r - cy;
    for (let c = c0; c <= c1; c++) {
      const dx = c - cx;
      if (dy * dy + dx * dx < r2) {
        masked[r * width + c] = 0;
      }
    }
  }
  return masked;
}

export async function resolveFftClickSnap(
  mag: Float32Array,
  width: number,
  height: number,
  imgRow: number,
  imgCol: number,
  snapRadius: number,
  findPeak: (
    maskedMag: Float32Array,
    width: number,
    height: number,
    col: number,
    row: number,
    radius: number,
  ) => Promise<{ row: number; col: number }> | { row: number; col: number },
  exclusionRadiusPx: number = 1.5,
): Promise<{ row: number; col: number }> {
  const cy = Math.floor(height / 2);
  const cx = Math.floor(width / 2);
  const masked = buildDcMaskedMagnitude(mag, width, height, exclusionRadiusPx);
  const snapped = await findPeak(masked, width, height, imgCol, imgRow, snapRadius);
  if (Math.hypot(snapped.row - cy, snapped.col - cx) >= exclusionRadiusPx) {
    return snapped;
  }

  // Fallback inside snapRadius: choose strongest pixel outside the DC exclusion disk.
  const r0 = Math.max(0, Math.floor(imgRow - snapRadius));
  const r1 = Math.min(height - 1, Math.ceil(imgRow + snapRadius));
  const c0 = Math.max(0, Math.floor(imgCol - snapRadius));
  const c1 = Math.min(width - 1, Math.ceil(imgCol + snapRadius));
  const r2 = exclusionRadiusPx * exclusionRadiusPx;
  let bestVal = 0;
  let bestRow = -1;
  let bestCol = -1;
  for (let r = r0; r <= r1; r++) {
    const dy = r - cy;
    for (let c = c0; c <= c1; c++) {
      const dx = c - cx;
      if (dy * dy + dx * dx < r2) continue;
      const val = mag[r * width + c];
      if (val > bestVal) {
        bestVal = val;
        bestRow = r;
        bestCol = c;
      }
    }
  }
  if (bestRow >= 0) return { row: bestRow, col: bestCol };

  // Keep raw non-DC offset when the user clicked >= 1 px from center.
  if (Math.hypot(imgRow - cy, imgCol - cx) >= 1) {
    return { row: imgRow, col: imgCol };
  }
  return snapped;
}
