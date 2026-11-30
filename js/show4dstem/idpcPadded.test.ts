import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as fftModule from "../display/fft";
import { computePaddedIdpcCpu, computePaddedIdpcGpuBuffer, isPow2Dims } from "./idpcPadded";

vi.mock("../display/fft", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../display/fft")>();
  return {
    ...actual,
    requireWebGPUFFT: vi.fn(actual.requireWebGPUFFT),
  };
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

beforeEach(() => {
  vi.stubGlobal("GPUBufferUsage", { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64 });
});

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

  it("destroys outBuf if requireWebGPUFFT rejects", async () => {
    const buffers: { destroy: ReturnType<typeof vi.fn> }[] = [];
    const device = {
      createBuffer: vi.fn(() => {
        const buf = { destroy: vi.fn() };
        buffers.push(buf);
        return buf;
      }),
      createShaderModule: vi.fn(() => ({})),
      createComputePipeline: vi.fn(() => ({ getBindGroupLayout: vi.fn(() => ({})) })),
      queue: { writeBuffer: vi.fn(), submit: vi.fn() },
    } as unknown as GPUDevice;
    const dummyInput = {} as GPUBuffer;

    vi.mocked(fftModule.requireWebGPUFFT).mockRejectedValueOnce(new Error("fft unavailable"));

    await expect(computePaddedIdpcGpuBuffer(device, dummyInput, dummyInput, 6, 6)).rejects.toThrow("fft unavailable");
    expect(buffers).toHaveLength(1);
    expect(buffers[0].destroy).toHaveBeenCalledTimes(1);
  });

  it("destroys outBuf and partial temp buffers if temporary buffer creation fails", async () => {
    const buffers: { destroy: ReturnType<typeof vi.fn> }[] = [];
    let allocCount = 0;
    const device = {
      createBuffer: vi.fn(() => {
        allocCount += 1;
        if (allocCount === 3) throw new Error("out of memory");
        const buf = { destroy: vi.fn() };
        buffers.push(buf);
        return buf;
      }),
      createShaderModule: vi.fn(() => ({})),
      createComputePipeline: vi.fn(() => ({ getBindGroupLayout: vi.fn(() => ({})) })),
      queue: { writeBuffer: vi.fn(), submit: vi.fn() },
    } as unknown as GPUDevice;
    const dummyInput = {} as GPUBuffer;

    vi.mocked(fftModule.requireWebGPUFFT).mockResolvedValueOnce({
      encodeFFT2D: vi.fn(),
    } as unknown as Awaited<ReturnType<typeof fftModule.requireWebGPUFFT>>);

    await expect(computePaddedIdpcGpuBuffer(device, dummyInput, dummyInput, 6, 6)).rejects.toThrow("out of memory");
    expect(buffers).toHaveLength(2);
    expect(buffers[0].destroy).toHaveBeenCalledTimes(1);
    expect(buffers[1].destroy).toHaveBeenCalledTimes(1);
  });

  it("destroys outBuf and all temp buffers if encoding throws", async () => {
    const buffers: { destroy: ReturnType<typeof vi.fn> }[] = [];
    const device = {
      createBuffer: vi.fn(() => {
        const buf = { destroy: vi.fn() };
        buffers.push(buf);
        return buf;
      }),
      createShaderModule: vi.fn(() => ({})),
      createComputePipeline: vi.fn(() => ({ getBindGroupLayout: vi.fn(() => ({})) })),
      createBindGroup: vi.fn(() => ({})),
      createCommandEncoder: vi.fn(() => ({
        beginComputePass: vi.fn(() => ({ setPipeline: vi.fn(), setBindGroup: vi.fn(), dispatchWorkgroups: vi.fn(), end: vi.fn() })),
        finish: vi.fn(),
      })),
      queue: { writeBuffer: vi.fn(), submit: vi.fn() },
    } as unknown as GPUDevice;
    const dummyInput = {} as GPUBuffer;

    vi.mocked(fftModule.requireWebGPUFFT).mockResolvedValueOnce({
      encodeFFT2D: vi.fn(() => { throw new Error("encode failed"); }),
    } as unknown as Awaited<ReturnType<typeof fftModule.requireWebGPUFFT>>);

    await expect(computePaddedIdpcGpuBuffer(device, dummyInput, dummyInput, 6, 6)).rejects.toThrow("encode failed");
    expect(buffers.length).toBeGreaterThanOrEqual(6);
    for (const buf of buffers) {
      expect(buf.destroy).toHaveBeenCalledTimes(1);
    }
  });
});
