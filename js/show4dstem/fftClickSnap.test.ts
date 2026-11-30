import { describe, expect, it } from "vitest";
import { findFFTPeak, fftClickReadout } from "../display/fft";
import { buildDcMaskedMagnitude, resolveFftClickSnap } from "./fftClickSnap";

describe("fftClickSnap", () => {
  it("excludes the center DC spike inside FFT_SNAP_RADIUS so near-center clicks snap to the real peak", async () => {
    const width = 48;
    const height = 48;
    const cy = 24;
    const cx = 24;
    const mag = new Float32Array(width * height);
    // Huge DC spike at (24, 24) and neighbor bleed inside distance < 1.5
    mag[cy * width + cx] = 1e6;
    mag[cy * width + (cx + 1)] = 2e5;
    mag[(cy - 1) * width + cx] = 2e5;
    // Real spot at (24, 27), distance = 3 px from center (within snap radius 5 of click at (24, 26))
    mag[24 * width + 27] = 500;

    // Unmasked findFFTPeak would latch onto DC at (24, 24) where fftClickReadout returns null
    const rawSnapped = findFFTPeak(mag, width, height, 26, 24, 5);
    expect(fftClickReadout(rawSnapped.row, rawSnapped.col, height, width, 1)).toBeNull();

    const snapped = await resolveFftClickSnap(
      mag,
      width,
      height,
      24,
      26,
      5,
      (arr, w, h, c, r, rad) => findFFTPeak(arr, w, h, c, r, rad),
      1.5,
    );
    expect(snapped.col).toBeCloseTo(27, 2);
    expect(snapped.row).toBeCloseTo(24, 2);
    const readout = fftClickReadout(snapped.row, snapped.col, height, width, 1);
    expect(readout).not.toBeNull();
  });

  it("masks only distance < 1.5 px from center without mutating the source array", () => {
    const mag = new Float32Array(9 * 9).fill(10);
    const masked = buildDcMaskedMagnitude(mag, 9, 9, 1.5);
    expect(mag[4 * 9 + 4]).toBe(10);
    expect(masked[4 * 9 + 4]).toBe(0);
    expect(masked[4 * 9 + 5]).toBe(0); // distance 1.0 < 1.5
    expect(masked[5 * 9 + 5]).toBe(0); // distance sqrt(2) ~= 1.414 < 1.5
    expect(masked[4 * 9 + 6]).toBe(10); // distance 2.0 >= 1.5
  });
});
