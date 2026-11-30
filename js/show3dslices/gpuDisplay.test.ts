// Targeted unit tests for GPU-resident Show3DSlices features:
// 1) VolumeRenderer logScale shader & uniform encoding (logScale, dataMin, dataMax)
// 2) GPUFftDisplayEngine wiring (`data-quantem-fft-webgpu`), zero mapAsync / computeAndRender
//    on zoom/pan/Log/colormap toggles, Side FFT skip on Z-scrub, alignment shift input, and
//    lazy `readMagnitudeAsync()` on FFT click.
import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { FftDisplayOptions } from "../display/fftDisplay";

const uniformWrites = vi.hoisted(() => [] as Uint8Array[]);
const textureCreations = vi.hoisted(() => [] as GPUTextureDescriptor[]);
const textureWrites = vi.hoisted(() => [] as { width: number; height: number; data: Uint8Array }[]);
const webgpuContextMocks = vi.hoisted(() => [] as { configure: ReturnType<typeof vi.fn>; unconfigure: ReturnType<typeof vi.fn> }[]);
const gpuDeviceState = vi.hoisted(() => ({
  mockDevice: {
    limits: undefined as Record<string, number> | undefined,
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer: (_buf: unknown, _offset: number, data: ArrayBuffer | ArrayBufferView) => {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        uniformWrites.push(Uint8Array.from(bytes));
      },
      writeTexture: vi.fn((_dst: unknown, data: ArrayBuffer | ArrayBufferView, _layout: unknown, size: { width?: number; height?: number }) => {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        textureWrites.push({
          width: size?.width ?? 0,
          height: size?.height ?? 0,
          data: Uint8Array.from(bytes),
        });
      }),
      submit: vi.fn(),
      onSubmittedWorkDone: vi.fn(() => Promise.resolve()),
    },
    createSampler: () => ({}),
    createBuffer: () => ({ destroy: vi.fn() }),
    createTexture: (desc: GPUTextureDescriptor) => {
      textureCreations.push(desc);
      return { createView: () => ({}), destroy: vi.fn() };
    },
    createBindGroupLayout: () => ({}),
    createShaderModule: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline: vi.fn(),
        setBindGroup: vi.fn(),
        draw: vi.fn(),
        end: vi.fn(),
      }),
      finish: () => ({}),
    }),
  },
}));

vi.mock("../display/device", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/device")>();
  return {
    ...original,
    getGPUDevice: async () => gpuDeviceState.mockDevice as unknown as GPUDevice,
    guardGPUMemory: <T>(_device: unknown, _label: string, fn: () => T) => fn(),
    onGPULost: () => () => {},
    webGPULostReason: () => null,
  };
});

interface MockFftRecord {
  computeCalls: { srcWidth: number; srcHeight: number; source: Float32Array; opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight"> }[];
  renderOnlyCalls: { recomputeRange: boolean; opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight"> }[];
  readMagnitudeCalls: number;
  readRangeCalls: number;
  disposed: boolean;
}

const fftEngineInstances = vi.hoisted(() => [] as MockFftRecord[]);

vi.mock("../display/fftDisplay", () => {
  class MockGPUFftDisplayEngine {
    record: MockFftRecord;
    private ready = false;
    private fftW = 0;
    private fftH = 0;

    constructor(_cmapEngine: unknown) {
      this.record = {
        computeCalls: [],
        renderOnlyCalls: [],
        readMagnitudeCalls: 0,
        readRangeCalls: 0,
        disposed: false,
      };
      fftEngineInstances.push(this.record);
    }

    async ensureReady(): Promise<boolean> {
      this.ready = true;
      return true;
    }

    isReady(): boolean {
      return this.ready;
    }

    getDims(): { fftW: number; fftH: number } {
      return { fftW: this.fftW, fftH: this.fftH };
    }

    computeAndRender(
      _ctx: GPUCanvasContext,
      source: Float32Array,
      srcWidth: number,
      srcHeight: number,
      opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight">,
    ): { fftW: number; fftH: number } {
      const nextPow2 = (v: number) => {
        let p = 1;
        while (p < v) p *= 2;
        return p;
      };
      this.fftW = nextPow2(srcWidth);
      this.fftH = nextPow2(srcHeight);
      this.record.computeCalls.push({ srcWidth, srcHeight, source: Float32Array.from(source), opts });
      return { fftW: this.fftW, fftH: this.fftH };
    }

    renderOnly(
      _ctx: GPUCanvasContext,
      opts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight">,
      recomputeRange: boolean,
    ): boolean {
      this.record.renderOnlyCalls.push({ recomputeRange, opts });
      return true;
    }

    async readRangeAndHistAsync() {
      this.record.readRangeCalls += 1;
      return null;
    }

    async readMagnitudeAsync() {
      this.record.readMagnitudeCalls += 1;
      if (this.fftW <= 0 || this.fftH <= 0) return null;
      return { data: new Float32Array(this.fftW * this.fftH).fill(1), width: this.fftW, height: this.fftH };
    }

    dispose(): void {
      this.record.disposed = true;
      this.ready = false;
    }
  }
  return { GPUFftDisplayEngine: MockGPUFftDisplayEngine };
});

vi.mock("../display/colormaps", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/colormaps")>();
  return {
    ...original,
    createGPUColormapEngine: async () => ({
      uploadVolume: () => true,
      uploadLUT: () => {},
      configureCanvas: (canvas: HTMLCanvasElement) => ({ canvas }) as unknown as GPUCanvasContext,
      renderVolumeSliceToImageBitmap: () => null,
      destroy: () => {},
    }),
  };
});

vi.mock("../display/fft", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/fft")>();
  return {
    ...original,
    getDisplayFFT: async () => ({
      path: "WebGPU" as const,
      fft2D: async (r: Float32Array, i: Float32Array) => ({ real: r, imag: i }),
      fft2DBatch: async () => [],
      fft2DInterleaved: async (c: Float32Array) => c,
    }),
  };
});

const peakRefinement = vi.hoisted(() => ({
  findFFTPeakBrowser: vi.fn(async (_mag: Float32Array, _w: number, _h: number, col: number, row: number) => ({ row, col })),
}));
vi.mock("../display/geometry", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../display/geometry")>()),
  findFFTPeakBrowser: peakRefinement.findFFTPeakBrowser,
}));

const { COLORMAPS } = await import("../display/colormaps");
const { VOLUME_SHADER, VolumeRenderer, DEFAULT_CAMERA } = await import("./webgpu-volume");
const { default: show3dslices } = await import("./index");

const NUM_SLICES = 4, NUM_ROWS = 12, NUM_COLS = 16;

function leaningVolume(lean: number): Float32Array {
  return Float32Array.from({ length: NUM_SLICES * NUM_ROWS * NUM_COLS }, (_, index) => (
    index % NUM_COLS === 6 + lean * Math.floor(index / (NUM_ROWS * NUM_COLS)) ? 1 : 0
  ));
}

class Model {
  values: Record<string, unknown> = {
    volume_bytes: new DataView(leaningVolume(1).buffer),
    volume_shape: [NUM_SLICES, NUM_ROWS, NUM_COLS],
    col_index: 8,
    row_index: 6,
    slice_index: 2,
    cmap: "inferno",
    auto_contrast: false,
    image_vmin_pct: 0,
    image_vmax_pct: 100,
    vmin: null,
    vmax: null,
    log_scale: false,
    flip: false,
    dim_labels: ["slice", "row", "col"],
    panel_count: 1,
    panel_titles: [],
    plane_visibility: [true, true],
    voxel_size_A: [0, 0, 0],
    slice_alignment: "auto",
    slice_alignment_cached: true,
    row_shift_px_per_slice: 0,
    col_shift_px_per_slice: -1,
    panel_shifts_px_per_slice: [{ row: 0, col: -1 }],
    show_controls: true,
    show_title: true,
    show_crosshair: true,
    view_state: {},
    oblique_angle: 0,
    oblique_profile_line: [],
    page_labels: [],
    n_pages: 1,
    page_idx: 0,
    panels_per_page: 0,
    active_panel: 0,
    slice_stretch: 30,
    fps: 30,
    show_fft: true,
  };
  listeners = new Map<string, Set<() => void>>();
  get(key: string) { return this.values[key]; }
  set(key: string, value: unknown) {
    this.values[key] = value;
    this.listeners.get(`change:${key}`)?.forEach(fn => fn());
  }
  save_changes = vi.fn();
  send = vi.fn();
  on(key: string, fn: () => void) {
    if (!this.listeners.has(key)) this.listeners.set(key, new Set());
    this.listeners.get(key)!.add(fn);
  }
  off(key: string, fn: () => void) { this.listeners.get(key)?.delete(fn); }
}

let el: HTMLDivElement;
let cleanup: (() => void) | undefined;

async function settle() {
  await act(async () => {
    for (let i = 0; i < 20; i++) await Promise.resolve();
  });
}

beforeEach(() => {
  uniformWrites.length = 0;
  textureCreations.length = 0;
  textureWrites.length = 0;
  webgpuContextMocks.length = 0;
  gpuDeviceState.mockDevice.limits = undefined;
  gpuDeviceState.mockDevice.queue.submit.mockClear();
  gpuDeviceState.mockDevice.queue.onSubmittedWorkDone.mockImplementation(() => Promise.resolve());
  fftEngineInstances.length = 0;
  peakRefinement.findFFTPeakBrowser.mockClear();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("GPUBufferUsage", { UNIFORM: 1, COPY_DST: 8 });
  vi.stubGlobal("GPUTextureUsage", { TEXTURE_BINDING: 4, COPY_DST: 2 });
  vi.stubGlobal("GPUShaderStage", { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
  vi.stubGlobal("ImageData", class {
    data: Uint8ClampedArray;
    constructor(readonly width: number, readonly height: number) {
      this.data = new Uint8ClampedArray(width * height * 4);
    }
  });
  Object.defineProperty(navigator, "gpu", {
    configurable: true,
    value: { getPreferredCanvasFormat: () => "bgra8unorm" },
  });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (this: HTMLCanvasElement, kind: string) {
    if (kind === "webgpu") {
      const ctx = {
        configure: vi.fn(),
        unconfigure: vi.fn(),
        getCurrentTexture: () => ({ createView: () => ({}) }),
      };
      webgpuContextMocks.push(ctx);
      return ctx as never;
    }
    return new Proxy({}, {
      get: (target: Record<string, unknown>, prop: string) => prop in target ? target[prop]
        : prop === "createImageData" ? (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h })
        : prop === "measureText" ? (text: string) => ({ width: text.length * 6 }) : () => undefined,
      set: (target: Record<string, unknown>, prop: string, value: unknown) => { target[prop] = value; return true; },
    }) as never;
  });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const width = this instanceof HTMLCanvasElement ? Math.max(1, this.width) : 300;
    const height = this instanceof HTMLCanvasElement ? Math.max(1, this.height) : 10;
    return { left: 0, top: 0, width, height, right: width, bottom: height, x: 0, y: 0, toJSON: () => ({}) };
  });
  el = document.createElement("div");
  document.body.append(el);
});

afterEach(async () => {
  act(() => cleanup?.());
  cleanup = undefined;
  await settle();
  el.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("encodes logScale, dataMin, and dataMax uniforms and applies signedLog1p in VOLUME_SHADER", async () => {
  expect(VOLUME_SHADER).toContain("fn signedLog1p");
  expect(VOLUME_SHADER).toContain("if (u.logScale == 1u)");
  expect(VOLUME_SHADER).toContain("u.dataMin");
  expect(VOLUME_SHADER).toContain("u.dataMax");

  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 });
  Object.defineProperty(canvas, "clientWidth", { configurable: true, value: 128 });
  Object.defineProperty(canvas, "clientHeight", { configurable: true, value: 128 });
  const renderer = await VolumeRenderer.create(canvas);
  const vol = Float32Array.from({ length: 64 }, (_, i) => -10 + i * (110 / 63));
  renderer.uploadVolume(vol, 4, 4, 4);
  const lut = new Uint8Array(256 * 3);
  renderer.uploadColormap(lut);

  const baseParams = {
    colIndex: 1,
    rowIndex: 1,
    sliceIndex: 1,
    numCols: 4,
    numRows: 4,
    numSlices: 4,
    opacity: 0.8,
    brightness: 1.0,
    slicePlaneMask: 0,
    slicePlaneOpacity: 0.35,
    vmin: 0.1,
    vmax: 0.9,
  };
  renderer.render({ ...baseParams, logScale: false }, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  await Promise.resolve();
  const linearBytes = uniformWrites[uniformWrites.length - 1];
  const linearU32 = new Uint32Array(linearBytes.buffer, linearBytes.byteOffset, linearBytes.byteLength / 4);
  const linearF32 = new Float32Array(linearBytes.buffer, linearBytes.byteOffset, linearBytes.byteLength / 4);
  expect(linearU32[46]).toBe(0);
  expect(linearF32[47]).toBeCloseTo(-10, 4);
  expect(linearF32[48]).toBeCloseTo(100, 4);

  renderer.render({ ...baseParams, logScale: true }, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  await Promise.resolve();
  const logBytes = uniformWrites[uniformWrites.length - 1];
  const logU32 = new Uint32Array(logBytes.buffer, logBytes.byteOffset, logBytes.byteLength / 4);
  expect(logU32[46]).toBe(1);
  renderer.dispose();
});

it("keeps GPU FFT resident across zoom/pan/Log/colormap toggles, skips Side on Z-scrub, aligns Side FFT, and reads magnitude lazily on click", async () => {
  const model = new Model();
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();

  expect(fftEngineInstances).toHaveLength(2);
  const [topFft, sideFft] = fftEngineInstances;
  expect(topFft.computeCalls).toHaveLength(1);
  expect(sideFft.computeCalls).toHaveLength(1);
  expect(topFft.readMagnitudeCalls).toBe(0);
  expect(sideFft.readMagnitudeCalls).toBe(0);

  // Side FFT received the aligned (straightened) oblique slice columns (cols 7 and 8 along 1..14 => indices 6, 7).
  expect(sideFft.computeCalls[0].source[6]).toBeCloseTo(0.5, 5);
  expect(sideFft.computeCalls[0].source[7]).toBeCloseTo(0.5, 5);

  const gpuCanvases = [...el.querySelectorAll<HTMLCanvasElement>('canvas[data-quantem-fft-webgpu="true"]')];
  expect(gpuCanvases).toHaveLength(2);

  // Colormap / Log / Auto toggles stay 100% GPU-resident via renderOnly with zero recompute or mapAsync.
  act(() => model.set("fft_colormap", "viridis"));
  await settle();
  expect(topFft.computeCalls).toHaveLength(1);
  expect(sideFft.computeCalls).toHaveLength(1);
  expect(topFft.renderOnlyCalls.at(-1)?.recomputeRange).toBe(false);
  expect(sideFft.renderOnlyCalls.at(-1)?.recomputeRange).toBe(false);

  act(() => model.set("fft_log_scale", true));
  await settle();
  expect(topFft.computeCalls).toHaveLength(1);
  expect(sideFft.computeCalls).toHaveLength(1);
  expect(topFft.renderOnlyCalls.at(-1)?.recomputeRange).toBe(true);
  expect(sideFft.renderOnlyCalls.at(-1)?.recomputeRange).toBe(true);

  act(() => model.set("fft_auto", false));
  await settle();
  expect(topFft.computeCalls).toHaveLength(1);
  expect(sideFft.computeCalls).toHaveLength(1);
  expect(topFft.renderOnlyCalls.at(-1)?.recomputeRange).toBe(true);

  // Wheel zoom on FFT panel 0 uses renderOnly with zero recompute or readback.
  const fftCanvas0 = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3dslices-fft-0"]')!;
  const beforeWheelRenderOnly = topFft.renderOnlyCalls.length;
  act(() => {
    fftCanvas0.dispatchEvent(new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: -120, clientX: 60, clientY: 60 }));
  });
  await new Promise(resolve => requestAnimationFrame(() => resolve(undefined)));
  expect(topFft.computeCalls).toHaveLength(1);
  expect(topFft.renderOnlyCalls.length).toBeGreaterThan(beforeWheelRenderOnly);
  expect(topFft.readMagnitudeCalls).toBe(0);
  expect(sideFft.readMagnitudeCalls).toBe(0);

  // Z-scrub recomputes Top FFT only and skips Side FFT completely.
  act(() => model.set("slice_index", 1));
  await settle();
  expect(topFft.computeCalls).toHaveLength(2);
  expect(sideFft.computeCalls).toHaveLength(1);

  // Clicking FFT panel 0 triggers lazy readMagnitudeAsync() + findFFTPeakBrowser.
  act(() => {
    fftCanvas0.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0, buttons: 1, clientX: 120, clientY: 120 }));
    fftCanvas0.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, button: 0, buttons: 0, clientX: 120, clientY: 120 }));
  });
  await settle();
  expect(topFft.readMagnitudeCalls).toBe(1);
  expect(peakRefinement.findFFTPeakBrowser).toHaveBeenCalledTimes(1);
});

it("encodes flip uniform in VolumeRenderer, clamps alpha & degenerate windows, and uploads un-reversed LUT", async () => {
  expect(VOLUME_SHADER).toContain("flip: u32");
  expect(VOLUME_SHADER).toContain("if (u.flip == 1u)");
  expect(VOLUME_SHADER).toContain("if (u.vmax <= u.vmin)");
  expect(VOLUME_SHADER).toContain("return 0.5;");
  expect(VOLUME_SHADER).toContain("min(1.0, intensity * u.opacity * stepSize * 10.0)");

  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 });
  Object.defineProperty(canvas, "clientWidth", { configurable: true, value: 128 });
  Object.defineProperty(canvas, "clientHeight", { configurable: true, value: 128 });
  const renderer = await VolumeRenderer.create(canvas);
  renderer.uploadVolume(Float32Array.from({ length: 64 }, (_, i) => i), 4, 4, 4);
  renderer.uploadColormap(COLORMAPS.plasma);

  const baseParams = {
    colIndex: 1, rowIndex: 1, sliceIndex: 1,
    numCols: 4, numRows: 4, numSlices: 4,
    opacity: 0.8, brightness: 1.0, slicePlaneMask: 0, slicePlaneOpacity: 0.35,
    vmin: 0.1, vmax: 0.9,
  };
  renderer.render({ ...baseParams, flip: false }, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  await Promise.resolve();
  const unflippedU32 = new Uint32Array(
    uniformWrites[uniformWrites.length - 1].buffer,
    uniformWrites[uniformWrites.length - 1].byteOffset,
    uniformWrites[uniformWrites.length - 1].byteLength / 4,
  );
  expect(unflippedU32[49]).toBe(0);

  renderer.render({ ...baseParams, flip: true }, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  await Promise.resolve();
  const flippedU32 = new Uint32Array(
    uniformWrites[uniformWrites.length - 1].buffer,
    uniformWrites[uniformWrites.length - 1].byteOffset,
    uniformWrites[uniformWrites.length - 1].byteLength / 4,
  );
  expect(flippedU32[49]).toBe(1);
  renderer.dispose();

  // Mounted widget with flip=true uploads un-reversed LUT and sets uniform flip=1.
  vi.spyOn(HTMLCanvasElement.prototype, "clientWidth", "get").mockReturnValue(256);
  vi.spyOn(HTMLCanvasElement.prototype, "clientHeight", "get").mockReturnValue(256);
  uniformWrites.length = 0;
  textureWrites.length = 0;
  const model = new Model();
  model.values.cmap = "plasma";
  model.values.flip = true;
  model.values.show_fft = false;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const lutWrite = [...textureWrites].reverse().find(w => w.width === 256 && w.height === 1);
  expect(lutWrite).toBeDefined();
  expect(lutWrite!.data[0]).toBe(COLORMAPS.plasma[0]);
  expect(lutWrite!.data[255 * 4]).toBe(COLORMAPS.plasma[255 * 3]);
  const lastUniform = uniformWrites[uniformWrites.length - 1];
  const lastU32 = new Uint32Array(lastUniform.buffer, lastUniform.byteOffset, lastUniform.byteLength / 4);
  expect(lastU32[49]).toBe(1);
});

it("guards VolumeRenderer dispose() and maxTextureDimension3D in uploadVolume()", async () => {
  gpuDeviceState.mockDevice.limits = { maxTextureDimension3D: 8 };
  const canvas = Object.assign(document.createElement("canvas"), { width: 64, height: 64 });
  Object.defineProperty(canvas, "clientWidth", { configurable: true, value: 64 });
  Object.defineProperty(canvas, "clientHeight", { configurable: true, value: 64 });
  const renderer = await VolumeRenderer.create(canvas);
  const ctxMock = webgpuContextMocks[0];

  const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
  const bigVol = new Float32Array(16 * 4 * 4).fill(1);
  renderer.uploadVolume(bigVol, 16, 4, 4);
  const lastTex = textureCreations[textureCreations.length - 1];
  expect(lastTex.size).toEqual([8, 4, 4]);
  expect(warnSpy).toHaveBeenCalled();

  let resolveWork!: () => void;
  gpuDeviceState.mockDevice.queue.onSubmittedWorkDone.mockImplementationOnce(
    () => new Promise<void>(resolve => { resolveWork = resolve; }),
  );
  const params = {
    colIndex: 0, rowIndex: 0, sliceIndex: 0,
    numCols: 16, numRows: 4, numSlices: 4,
    opacity: 0.5, brightness: 1, slicePlaneMask: 0, slicePlaneOpacity: 0.25,
    vmin: 0, vmax: 1,
  };
  renderer.render(params, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  // Queue a waiting render while inFlight, then dispose before work resolves.
  renderer.render(params, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  const submitsBeforeDispose = gpuDeviceState.mockDevice.queue.submit.mock.calls.length;
  renderer.dispose();
  expect(ctxMock.unconfigure).toHaveBeenCalledTimes(1);

  resolveWork();
  await settle();
  renderer.render(params, DEFAULT_CAMERA, [0, 0, 0], { sliceStretch: 1, orthographic: false });
  renderer.uploadVolume(bigVol, 16, 4, 4);
  renderer.uploadColormap(COLORMAPS.inferno);
  expect(gpuDeviceState.mockDevice.queue.submit.mock.calls.length).toBe(submitsBeforeDispose);
});

it("clears fftClickInfo on slice/oblique/panel change, resets fftGpuActive on panel switch, and commits fftPanDrag on mouseleave", async () => {
  const twoPanels = new Float32Array(2 * NUM_SLICES * NUM_ROWS * NUM_COLS);
  twoPanels.set(leaningVolume(1));
  twoPanels.set(leaningVolume(-1), NUM_SLICES * NUM_ROWS * NUM_COLS);
  const model = new Model();
  model.values.volume_bytes = new DataView(twoPanels.buffer);
  model.values.panel_count = 2;
  model.values.panel_shifts_px_per_slice = [{ row: 0, col: -1 }, { row: 0, col: 1 }];
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();

  const fftCanvas0 = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3dslices-fft-0"]')!;
  const fftCanvas1 = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3dslices-fft-1"]')!;

  // Click Top FFT to display fftClickInfo, then change slice_index -> clears.
  act(() => {
    fftCanvas0.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0, buttons: 1, clientX: 120, clientY: 120 }));
    fftCanvas0.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, button: 0, buttons: 0, clientX: 120, clientY: 120 }));
  });
  await settle();
  expect(el.textContent).toContain("dist=");

  act(() => model.set("slice_index", 1));
  await settle();
  expect(el.textContent).not.toContain("dist=");

  // Click Side FFT (480x4 canvas) to display fftClickInfo, then change oblique_angle -> clears.
  act(() => {
    fftCanvas1.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0, buttons: 1, clientX: 120, clientY: 1 }));
    fftCanvas1.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, button: 0, buttons: 0, clientX: 120, clientY: 1 }));
  });
  await settle();
  expect(el.textContent).toContain("dist=");

  act(() => model.set("oblique_angle", 45));
  await settle();
  expect(el.textContent).not.toContain("dist=");

  // Click Top FFT, then switch active_panel -> clears and recomputes GPU FFT for panel 1.
  act(() => {
    fftCanvas0.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0, buttons: 1, clientX: 120, clientY: 120 }));
    fftCanvas0.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, button: 0, buttons: 0, clientX: 120, clientY: 120 }));
  });
  await settle();
  expect(el.textContent).toContain("dist=");
  const prevTopComputes = fftEngineInstances[0].computeCalls.length;
  act(() => model.set("active_panel", 1));
  await settle();
  expect(el.textContent).not.toContain("dist=");
  expect(fftEngineInstances[0].computeCalls.length).toBeGreaterThan(prevTopComputes);

  // Pan FFT and leave canvas -> commits pan to view_state.fft_zooms.
  const fftBox0 = fftCanvas0.parentElement!;
  act(() => {
    fftCanvas0.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0, buttons: 1, clientX: 50, clientY: 50 }));
    fftCanvas0.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, button: 0, buttons: 1, clientX: 80, clientY: 70 }));
    fftBox0.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body }));
  });
  await settle();
  const viewState = model.get("view_state") as { fft_zooms?: { panX: number; panY: number }[] };
  expect(viewState.fft_zooms?.[0].panX).toBeGreaterThan(0);
  expect(viewState.fft_zooms?.[0].panY).toBeGreaterThan(0);
});
