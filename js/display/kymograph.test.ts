import { describe, expect, it } from "vitest";
import { computeKymoLineLength, formatKymoHeaderDims } from "./kymograph";
import { sampleLineProfile, sampleLineProfileUint8 } from "./geometry";
import { percentileClip, signedLog1p } from "./stats";
import { shownLimits } from "../show3d/flipSign";

describe("kymograph helpers", () => {
  it("matches sampleLineProfile sample counts along horizontal, vertical, and diagonal lines", () => {
    const img = Float32Array.from({ length: 12 }, (_, i) => i);
    const cases: [number, number, number, number][] = [
      [0, 0, 0, 3],
      [0, 0, 2, 0],
      [0, 0, 2, 3],
      [0.25, 0.5, 2.25, 3.5],
    ];
    for (const [r0, c0, r1, c1] of cases) {
      expect(computeKymoLineLength(r0, c0, r1, c1)).toBe(
        sampleLineProfile(img, 4, 3, r0, c0, r1, c1, 1).length,
      );
      const u8 = Uint8Array.from(img, (v) => v * 10);
      expect(computeKymoLineLength(r0, c0, r1, c1)).toBe(
        sampleLineProfileUint8(u8, 0, 110, 4, 3, r0, c0, r1, c1, 3).length,
      );
    }
  });

  it("formats depth/time physical extent rather than frame count as length", () => {
    expect(formatKymoHeaderDims(50, 120, 20, "A")).toBe("50×120 · 100 nm");
    expect(formatKymoHeaderDims(40, 80, 0.5, "s")).toBe("40×80 · 20.0 s");
    expect(formatKymoHeaderDims(40, 80, 0, "")).toBe("40×80 px");
  });

  it("preserves signed symmetry under signedLog1p and flipSign", () => {
    const kymo = Float32Array.from([-8, -4, -1, 0, 1, 4, 8]);
    const clip = percentileClip(kymo, 0.5, 99.5);
    const logMin = signedLog1p(clip.vmin);
    const logMax = signedLog1p(clip.vmax);
    expect(logMin).toBeLessThan(0);
    expect(logMax).toBeGreaterThan(0);
    expect(logMin).toBeCloseTo(-logMax, 3);
    const flipped = shownLimits(logMin, logMax, true);
    expect(flipped.vmin).toBeCloseTo(-logMax, 6);
    expect(flipped.vmax).toBeCloseTo(-logMin, 6);
  });
});
