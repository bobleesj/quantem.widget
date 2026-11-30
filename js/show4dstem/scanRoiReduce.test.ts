import { afterEach, describe, expect, it, vi } from "vitest";
import { reduceComputeFramesByMode, reduceCpuStackMax, reduceGpuChunksMax, type ScanReduceComputeLike } from "./scanRoiReduce";

afterEach(() => {
  vi.unstubAllGlobals();
});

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

  it("ignores NaN and Infinity in float32 CPU stacks and frameAt fallback", async () => {
    const f32 = new Float32Array([
      Number.NaN, -12, Number.POSITIVE_INFINITY, Number.NaN,
      -5, Number.NaN, 7, Number.NaN,
    ]);
    const cpuMax = reduceCpuStackMax(new Uint8Array(f32.buffer), new Uint32Array([1, 1]), 4, 2);
    expect(Array.from(cpuMax)).toEqual([-5, -12, 7, 0]);

    const frames = [
      new Float32Array([Number.NaN, -8, Number.NEGATIVE_INFINITY, Number.NaN]),
      new Float32Array([-3, Number.NaN, 4, Number.NaN]),
    ];
    const compute: ScanReduceComputeLike = {
      mode: 2,
      detSize: 4,
      reduceFrames: vi.fn(),
      frameAt: vi.fn(async (idx: number) => frames[idx]),
    };
    const frameMax = await reduceComputeFramesByMode(compute, new Uint32Array([1, 1]), "max");
    expect(Array.from(frameMax)).toEqual([-3, -8, 4, 0]);
  });

  it("destroys all GPU buffers and guards unmap on reduceGpuChunksMax errors", async () => {
    vi.stubGlobal("GPUBufferUsage", { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, MAP_READ: 1 });
    vi.stubGlobal("GPUMapMode", { READ: 1 });

    const created: { mapState: string; destroy: ReturnType<typeof vi.fn>; unmap: ReturnType<typeof vi.fn>; mapAsync: ReturnType<typeof vi.fn>; getMappedRange: ReturnType<typeof vi.fn> }[] = [];
    let mapMode: "reject" | "throwAfterMap" = "reject";
    const device = {
      createShaderModule: vi.fn(() => ({})),
      createComputePipeline: vi.fn(() => ({ getBindGroupLayout: vi.fn(() => ({})) })),
      createBindGroup: vi.fn(() => ({})),
      createCommandEncoder: vi.fn(() => ({
        beginComputePass: vi.fn(() => ({ setPipeline: vi.fn(), setBindGroup: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn() })),
        copyBufferToBuffer: vi.fn(),
        finish: vi.fn(),
      })),
      createBuffer: vi.fn(() => {
        const buf = {
          mapState: "unmapped",
          destroy: vi.fn(),
          unmap: vi.fn(() => { buf.mapState = "unmapped"; }),
          mapAsync: vi.fn(async () => {
            if (mapMode === "reject") throw new Error("map rejected");
            buf.mapState = "mapped";
          }),
          getMappedRange: vi.fn(() => {
            throw new Error("mapped range failed");
          }),
        };
        created.push(buf);
        return buf;
      }),
      queue: { writeBuffer: vi.fn(), submit: vi.fn() },
    } as unknown as GPUDevice;

    const chunks = [{ buffer: {} as GPUBuffer, startScan: 0, nScan: 2 }];
    await expect(reduceGpuChunksMax(device, chunks, new Uint32Array([1, 1]), 4, 1)).rejects.toThrow("map rejected");
    expect(created).toHaveLength(4);
    for (const buf of created) {
      expect(buf.destroy).toHaveBeenCalledTimes(1);
      expect(buf.unmap).not.toHaveBeenCalled();
    }

    created.length = 0;
    mapMode = "throwAfterMap";
    await expect(reduceGpuChunksMax(device, chunks, new Uint32Array([1, 1]), 4, 1)).rejects.toThrow("mapped range failed");
    expect(created).toHaveLength(4);
    const readBuf = created[1];
    expect(readBuf.unmap).toHaveBeenCalledTimes(1);
    for (const buf of created) {
      expect(buf.destroy).toHaveBeenCalledTimes(1);
    }
  });
});
