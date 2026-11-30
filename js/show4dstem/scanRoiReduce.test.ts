import { describe, expect, it, vi } from "vitest";
import { reduceComputeFramesByMode, reduceCpuStackMax, type ScanReduceComputeLike } from "./scanRoiReduce";

function makeUint16Bytes(values: number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < values.length; i++) {
    view.setUint16(i * 2, values[i], true);
  }
  return bytes;
}

describe("scanRoiReduce", () => {
  it("computes true element-wise max on uint8 stacks and differs from mean/sum", async () => {
    // 4 scan positions, 4 detector pixels each
    // s0: [10, 20,  5,  1]
    // s1: [30,  5, 40,  2]
    // s2: [ 5, 50,  5,  3]
    // s3: [99, 99, 99, 99] (not in mask!)
    const cpuStack = new Uint8Array([
      10, 20, 5, 1,
      30, 5, 40, 2,
      5, 50, 5, 3,
      99, 99, 99, 99,
    ]);
    const scanMask = new Uint32Array([1, 1, 1, 0]);

    const reduceFrames = vi.fn(async (mask: Uint32Array, mean = true) => {
      const out = new Float32Array(4);
      let count = 0;
      for (let s = 0; s < 4; s++) {
        if (!mask[s]) continue;
        count++;
        for (let k = 0; k < 4; k++) out[k] += cpuStack[s * 4 + k];
      }
      if (mean && count > 0) for (let k = 0; k < 4; k++) out[k] /= count;
      return out;
    });

    const compute: ScanReduceComputeLike = {
      mode: 1,
      detSize: 4,
      reduceFrames,
      frameAt: vi.fn(),
    };

    const maxDp = await reduceComputeFramesByMode(compute, scanMask, "max", { cpuStack });
    const meanDp = await reduceComputeFramesByMode(compute, scanMask, "mean", { cpuStack });
    const sumDp = await reduceComputeFramesByMode(compute, scanMask, "sum", { cpuStack });

    expect(Array.from(maxDp)).toEqual([30, 50, 40, 3]);
    expect(Array.from(meanDp)).toEqual([15, 25, Math.fround(50 / 3), 2]);
    expect(Array.from(sumDp)).toEqual([45, 75, 50, 6]);
    expect(maxDp).not.toEqual(meanDp);
    expect(reduceFrames).toHaveBeenCalledTimes(2); // only called for mean & sum
  });

  it("handles uint16 stacks, float32 negative values, badPx masking, and empty masks", () => {
    const u16Bytes = makeUint16Bytes([
      100, 500, 12,
      400, 200, 900,
    ]);
    const mask = new Uint32Array([1, 1]);
    const maxU16 = reduceCpuStackMax(u16Bytes, mask, 3, 0, new Uint32Array([2]));
    expect(Array.from(maxU16)).toEqual([400, 500, 0]);

    const f32 = new Float32Array([
      -10, -2, 5,
      -4, -8, -1,
    ]);
    const f32Bytes = new Uint8Array(f32.buffer);
    const maxF32 = reduceCpuStackMax(f32Bytes, mask, 3, 2);
    expect(Array.from(maxF32)).toEqual([-4, -2, 5]);

    const empty = reduceCpuStackMax(u16Bytes, new Uint32Array([0, 0]), 3, 0);
    expect(Array.from(empty)).toEqual([0, 0, 0]);
  });

  it("falls back to batched frameAt max when no raw cpuStack or gpuChunks are passed", async () => {
    const frames = [
      new Float32Array([2, 18, 0, 4]),
      new Float32Array([12, 6, 9, 1]),
      new Float32Array([100, 100, 100, 100]),
    ];
    const compute: ScanReduceComputeLike = {
      mode: 1,
      detSize: 4,
      badPx: new Uint32Array([3]),
      reduceFrames: vi.fn(),
      frameAt: vi.fn(async (idx: number) => frames[idx]),
    };

    const result = await reduceComputeFramesByMode(compute, new Uint32Array([1, 1, 0]), "max");
    expect(Array.from(result)).toEqual([12, 18, 9, 0]);
    expect(compute.frameAt).toHaveBeenCalledTimes(2);
  });
});
