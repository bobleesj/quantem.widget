import { describe, expect, it } from "vitest";
import { computeStackMeanFrame, detectColumns, nearestColumn, snapProfilePoint, snapProfilePoints } from "./columnSnap";

function makeLatticeWedgeImage(width: number, height: number, polarity: "bright" | "dark" = "bright") {
  const data = new Float32Array(width * height);
  const centers: { row: number; col: number }[] = [];
  const step = 12;
  const sign = polarity === "dark" ? -1 : 1;
  for (let r = 10; r <= height - 10; r += step) {
    for (let c = 10; c <= width - 10; c += step) {
      // Slightly sub-pixel offset to test quadratic refinement
      centers.push({ row: r + 0.25, col: c - 0.25 });
    }
  }
  for (let r = 0; r < height; r++) {
    // Sloped wedge background across col
    const bg = 10 + 0.08 * cSum(r, width);
    for (let c = 0; c < width; c++) {
      data[r * width + c] = bg + 0.05 * c;
    }
  }
  for (const peak of centers) {
    const rMin = Math.max(0, Math.floor(peak.row - 6));
    const rMax = Math.min(height - 1, Math.ceil(peak.row + 6));
    const cMin = Math.max(0, Math.floor(peak.col - 6));
    const cMax = Math.min(width - 1, Math.ceil(peak.col + 6));
    const amp = 4.0 * (0.5 + peak.col / width) * sign;
    for (let r = rMin; r <= rMax; r++) {
      for (let c = cMin; c <= cMax; c++) {
        const d2 = (r - peak.row) ** 2 + (c - peak.col) ** 2;
        data[r * width + c] += amp * Math.exp(-d2 / (2 * 1.45 * 1.45));
      }
    }
  }
  return { data, centers };
}

function cSum(r: number, width: number): number {
  return (r / Math.max(1, width)) * 2;
}

describe("columnSnap", () => {
  it("detects bright peaks on a sloped wedge background with sub-pixel accuracy", () => {
    const width = 96;
    const height = 96;
    const { data, centers } = makeLatticeWedgeImage(width, height, "bright");
    const result = detectColumns(data, width, height, { polarity: "bright", sensitivity: 0.5 });
    expect(result.spacingPx).toBeGreaterThanOrEqual(6);
    expect(result.spacingPx).toBeLessThanOrEqual(12);
    expect(result.columns.length).toBeGreaterThanOrEqual(centers.length - 4);

    for (const expected of centers) {
      const hit = nearestColumn(result.columns, expected.row, expected.col, 1.5);
      expect(hit).not.toBeNull();
      expect(hit!.dist).toBeLessThan(0.25);
    }
  });

  it("detects dark columns when polarity is dark", () => {
    const width = 84;
    const height = 84;
    const { data, centers } = makeLatticeWedgeImage(width, height, "dark");
    const result = detectColumns(data, width, height, { polarity: "dark", sensitivity: 0.55 });
    expect(result.columns.length).toBeGreaterThanOrEqual(centers.length - 4);
    for (const expected of centers) {
      const hit = nearestColumn(result.columns, expected.row, expected.col, 1.5);
      expect(hit).not.toBeNull();
    }
  });

  it("snaps points within radius and preserves distant freehand points", () => {
    const peaks = [
      { row: 12.2, col: 14.8, strength: 10 },
      { row: 36.4, col: 42.1, strength: 9 },
    ];
    const inside = snapProfilePoint({ row: 13.5, col: 16.0 }, peaks, 4);
    expect(inside.snappedIndex).toBe(0);
    expect(inside.point).toEqual({ row: 12.2, col: 14.8 });

    const outside = snapProfilePoint({ row: 80, col: 80 }, peaks, 4);
    expect(outside.snappedIndex).toBeNull();
    expect(outside.point).toEqual({ row: 80, col: 80 });

    const both = snapProfilePoints(
      [
        { row: 11.8, col: 15.2 },
        { row: 35.9, col: 41.5 },
      ],
      peaks,
      4,
    );
    expect(both.snapped).toBe(true);
    expect(both.points).toEqual([
      { row: 12.2, col: 14.8 },
      { row: 36.4, col: 42.1 },
    ]);
  });

  it("computes stack mean across grayscale frames", () => {
    const f0 = new Float32Array([1, 2, 3, 4]);
    const f1 = new Float32Array([3, 4, 5, 6]);
    const mean = computeStackMeanFrame((i) => (i === 0 ? f0 : f1), 2, 2, 2, false);
    expect(Array.from(mean!)).toEqual([2, 3, 4, 5]);
  });

  it("detects a 512x512 power-of-2 lattice without stride aliasing", () => {
    const width = 512;
    const height = 512;
    const data = new Float32Array(width * height);
    const step = 32;
    const centers: { row: number; col: number }[] = [];
    for (let r = 32; r <= height - 32; r += step) {
      for (let c = 32; c <= width - 32; c += step) {
        centers.push({ row: r + 0.2, col: c - 0.15 });
      }
    }
    for (const peak of centers) {
      const rMin = Math.max(0, Math.floor(peak.row - 8));
      const rMax = Math.min(height - 1, Math.ceil(peak.row + 8));
      const cMin = Math.max(0, Math.floor(peak.col - 8));
      const cMax = Math.min(width - 1, Math.ceil(peak.col + 8));
      for (let r = rMin; r <= rMax; r++) {
        for (let c = cMin; c <= cMax; c++) {
          const d2 = (r - peak.row) ** 2 + (c - peak.col) ** 2;
          data[r * width + c] += 8.0 * Math.exp(-d2 / (2 * 2.2 * 2.2));
        }
      }
    }
    const result = detectColumns(data, width, height, { polarity: "bright", sensitivity: 0.5 });
    expect(result.spacingPx).toBeGreaterThanOrEqual(14);
    expect(result.spacingPx).toBeLessThanOrEqual(32);
    expect(result.columns.length).toBeGreaterThanOrEqual(centers.length - 4);
    for (const expected of centers) {
      const hit = nearestColumn(result.columns, expected.row, expected.col, 1.5);
      expect(hit).not.toBeNull();
      expect(hit!.dist).toBeLessThan(0.35);
    }
  });

  it("handles large column spacing without Gaussian kernel truncation or spacing collapse", () => {
    const size = 256;
    const data = new Float32Array(size * size);
    const step = 28;
    const centers: { row: number; col: number }[] = [];
    for (let r = 28; r <= size - 28; r += step) {
      for (let c = 28; c <= size - 28; c += step) {
        centers.push({ row: r, col: c });
      }
    }
    // Deterministic low-amplitude background noise to verify spacing does not collapse to 4.
    let seed = 1337;
    for (let i = 0; i < data.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      data[i] = ((seed & 0xffff) / 65535 - 0.5) * 0.2;
    }
    for (const peak of centers) {
      const rMin = Math.max(0, peak.row - 10);
      const rMax = Math.min(size - 1, peak.row + 10);
      const cMin = Math.max(0, peak.col - 10);
      const cMax = Math.min(size - 1, peak.col + 10);
      for (let r = rMin; r <= rMax; r++) {
        for (let c = cMin; c <= cMax; c++) {
          const d2 = (r - peak.row) ** 2 + (c - peak.col) ** 2;
          data[r * size + c] += 10.0 * Math.exp(-d2 / (2 * 3.0 * 3.0));
        }
      }
    }
    const result = detectColumns(data, size, size, { polarity: "bright", sensitivity: 0.5 });
    expect(result.spacingPx).toBeGreaterThanOrEqual(12);
    expect(result.spacingPx).toBeLessThanOrEqual(28);
    expect(result.columns.length).toBe(centers.length);
    for (const expected of centers) {
      const hit = nearestColumn(result.columns, expected.row, expected.col, 1.5);
      expect(hit).not.toBeNull();
      expect(hit!.dist).toBeLessThan(0.4);
    }

    // Noisy flat crop must not collapse spacingPx to 4.
    const flatNoise = new Float32Array(128 * 128);
    for (let i = 0; i < flatNoise.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      flatNoise[i] = ((seed & 0xffff) / 65535 - 0.5) * 0.1;
    }
    const flatRes = detectColumns(flatNoise, 128, 128);
    expect(flatRes.spacingPx).toBeGreaterThanOrEqual(6);
  });
});
