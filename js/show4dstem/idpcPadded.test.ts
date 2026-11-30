import { describe, expect, it } from "vitest";
import { computePaddedIdpcCpu, isPow2Dims } from "./idpcPadded";

function pearsonCorrelation(a: Float32Array, b: Float32Array): number {
  const n = a.length;
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= n;
  meanB /= n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  return num / Math.sqrt(denA * denB);
}

describe("idpcPadded", () => {
  it("detects power-of-two dimensions accurately", () => {
    expect(isPow2Dims(32, 64)).toBe(true);
    expect(isPow2Dims(48, 48)).toBe(false);
    expect(isPow2Dims(48, 64)).toBe(false);
    expect(isPow2Dims(0, 32)).toBe(false);
  });

  it("integrates non-power-of-two 48x48 gradients accurately via zero-padding", () => {
    const rows = 48;
    const cols = 48;
    const expected = new Float32Array(rows * cols);
    const dpcRow = new Float32Array(rows * cols);
    const dpcCol = new Float32Array(rows * cols);

    // Localized synthetic potential that smoothly vanishes near boundaries
    for (let r = 0; r < rows; r++) {
      const yr = (r - (rows - 1) / 2) / 7;
      for (let c = 0; c < cols; c++) {
        const xc = (c - (cols - 1) / 2) / 7;
        const g = Math.exp(-(yr * yr + xc * xc));
        const idx = r * cols + c;
        expected[idx] = g;
        dpcRow[idx] = g * (-2 * yr / 7);
        dpcCol[idx] = g * (-2 * xc / 7);
      }
    }

    const integrated = computePaddedIdpcCpu(dpcRow, dpcCol, rows, cols);
    expect(integrated.length).toBe(rows * cols);
    expect(Number.isFinite(integrated[0])).toBe(true);
    expect(pearsonCorrelation(integrated, expected)).toBeGreaterThan(0.99);
  });

  it("integrates rectangular non-power-of-two 36x50 grids accurately", () => {
    const rows = 36;
    const cols = 50;
    const expected = new Float32Array(rows * cols);
    const dpcRow = new Float32Array(rows * cols);
    const dpcCol = new Float32Array(rows * cols);

    for (let r = 0; r < rows; r++) {
      const yr = (r - (rows - 1) / 2) / 6;
      for (let c = 0; c < cols; c++) {
        const xc = (c - (cols - 1) / 2) / 8;
        const g = Math.exp(-(yr * yr + xc * xc));
        const idx = r * cols + c;
        expected[idx] = g;
        dpcRow[idx] = g * (-2 * yr / 6);
        dpcCol[idx] = g * (-2 * xc / 8);
      }
    }

    const integrated = computePaddedIdpcCpu(dpcRow, dpcCol, rows, cols);
    expect(integrated.length).toBe(rows * cols);
    expect(pearsonCorrelation(integrated, expected)).toBeGreaterThan(0.99);
  });
});
