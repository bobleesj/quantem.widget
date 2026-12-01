import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const uniformWrites = vi.hoisted(() => [] as Uint8Array[]);
const textureWrites = vi.hoisted(() => [] as Uint8Array[]);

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
      writeTexture: vi.fn((_dst: unknown, data: ArrayBuffer | ArrayBufferView) => {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        textureWrites.push(Uint8Array.from(bytes));
      }),
      submit: vi.fn(),
      onSubmittedWorkDone: vi.fn(() => Promise.resolve()),
    },
    createSampler: () => ({}),
    createBuffer: () => ({ destroy: vi.fn() }),
    createTexture: () => ({ createView: () => ({}), destroy: vi.fn() }),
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

const {
  VOLUME_SHADER,
  VolumeRenderer,
  DEFAULT_CAMERA,
  computePhysicalAspect,
  fitCameraDistance,
  projectVolumePoint,
} = await import("../show3dslices/webgpu-volume");
const { detectAtoms3D, estimateAutoVacuumFloor } = await import("./atomDetect");
const { computeVolumeDiff, getDiffColormapLut } = await import("./diff");
const { ANIMATION_PRESETS, evaluateAnimationPreset } = await import("./animations");
const { default: show3dvolume } = await import("./index");

function makeAtomicLatticeVolume(
  nS: number,
  nR: number,
  nC: number,
  sites: { slice: number; row: number; col: number; amp: number }[],
  sigma = 1.15,
): Float32Array {
  const vol = new Float32Array(nS * nR * nC);
  for (let s = 0; s < nS; s++) {
    for (let r = 0; r < nR; r++) {
      for (let c = 0; c < nC; c++) {
        let v = 0.05;
        for (const site of sites) {
          const ds = s - site.slice;
          const dr = r - site.row;
          const dc = c - site.col;
          v += site.amp * Math.exp(-(ds * ds + dr * dr + dc * dc) / (2 * sigma * sigma));
        }
        vol[s * nR * nC + r * nC + c] = v;
      }
    }
  }
  return vol;
}

class MockModel {
  values: Record<string, unknown>;
  listeners = new Map<string, Set<() => void>>();

  constructor(overrides: Record<string, unknown> = {}) {
    const sites = [
      { slice: 4, row: 7, col: 7, amp: 1.0 },
      { slice: 4, row: 7, col: 15, amp: 0.9 },
      { slice: 8, row: 15, col: 7, amp: 0.45 },
      { slice: 8, row: 15, col: 15, amp: 0.95 },
    ];
    const single = makeAtomicLatticeVolume(12, 24, 24, sites);
    const stacked = new Float32Array(single.length * 2);
    stacked.set(single, 0);
    stacked.set(single, single.length);
    this.values = {
      volume_bytes: new DataView(stacked.buffer),
      volume_shape: [12, 24, 24],
      volume_dtype: "float32",
      offline: false,
      _offline_min: 0,
      _offline_max: 1,
      _offline_mins: [],
      _offline_maxs: [],
      _export_light: false,
      panel_count: 2,
      active_panel: 0,
      panel_titles: ["Ground Truth", "Reconstruction"],
      n_pages: 1,
      page_idx: 0,
      panels_per_page: 0,
      page_labels: [],
      title: "Dual Volume Comparison",
      show_title: true,
      voxel_size_A: [2.0, 0.5, 0.5],
      dim_labels: ["slice", "row", "col"],
      panel_width_px: 450,
      show_controls: true,
      controls_collapsed: false,
      auto_hide_controls: true,
      cmap: "plasma",
      log_scale: false,
      flip: false,
      auto_contrast: true,
      vmin: null,
      vmax: null,
      image_vmin_pct: 0,
      image_vmax_pct: 100,
      render_mode: "isosurface",
      threshold_floor: 0.12,
      volume_opacity: 0.85,
      gamma: 1.0,
      iso_level: 0.35,
      orthographic: true,
      show_colorbar: false,
      show_axes: false,
      show_clip_box: true,
      show_scale_bar: true,
      slice_stretch: 1.0,
      clip_z: [0, 1],
      clip_row: [0, 1],
      clip_col: [0, 1],
      view: "tilted",
      size: "medium",
      view_state: {},
      turntable: false,
      turntable_speed: 1.0,
      animation_preset: "showcase",
      markers: [],
      show_markers: false,
      marker_size: 4.5,
      show_diff: false,
      diff_mode: "signed",
      diff_align: "raw",
      diff_cmap: "RdBu_r",
      diff_panels: [0, 1],
      diff_floor: 0.15,
      diff_iso_level: 0.25,
      export_enabled: false,
      export_request: "",
      export_status: "",
      export_payload: new DataView(new ArrayBuffer(0)),
      export_payload_id: "",
      export_filename: "",
      ...overrides,
    };
  }

  get(key: string) {
    return this.values[key];
  }

  set(key: string, value: unknown) {
    this.values[key] = value;
    this.listeners.get(`change:${key}`)?.forEach((fn) => fn());
  }

  save_changes = vi.fn();
  send = vi.fn();

  on(key: string, fn: () => void) {
    if (!this.listeners.has(key)) this.listeners.set(key, new Set());
    this.listeners.get(key)!.add(fn);
  }

  off(key: string, fn: () => void) {
    this.listeners.get(key)?.delete(fn);
  }
}

let container: HTMLDivElement;
let cleanup: (() => void) | undefined;

async function flushMicrotasks() {
  await act(async () => {
    for (let i = 0; i < 16; i++) await Promise.resolve();
  });
}

beforeEach(() => {
  uniformWrites.length = 0;
  textureWrites.length = 0;
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("GPUBufferUsage", { UNIFORM: 1, COPY_DST: 8, COPY_SRC: 4, MAP_READ: 1 });
  vi.stubGlobal("GPUTextureUsage", { TEXTURE_BINDING: 4, COPY_DST: 2, RENDER_ATTACHMENT: 16, COPY_SRC: 1 });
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
      return {
        configure: vi.fn(),
        unconfigure: vi.fn(),
        getCurrentTexture: () => ({ createView: () => ({}) }),
      } as never;
    }
    return new Proxy(
      {},
      {
        get: (target: Record<string, unknown>, prop: string) =>
          prop in target
            ? target[prop]
            : prop === "createImageData"
              ? (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h })
              : prop === "measureText"
                ? (text: string) => ({ width: text.length * 6 })
                : () => undefined,
        set: (target: Record<string, unknown>, prop: string, value: unknown) => {
          target[prop] = value;
          return true;
        },
      },
    ) as never;
  });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(() => ({
    left: 0, top: 0, width: 320, height: 320, right: 320, bottom: 320, x: 0, y: 0, toJSON: () => ({}),
  }));
  Object.defineProperty(HTMLCanvasElement.prototype, "clientWidth", { configurable: true, value: 320 });
  Object.defineProperty(HTMLCanvasElement.prototype, "clientHeight", { configurable: true, value: 320 });

  container = document.createElement("div");
  document.body.appendChild(container);
});

afterEach(async () => {
  act(() => cleanup?.());
  cleanup = undefined;
  await flushMicrotasks();
  container.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("packs renderMode, transfer function, clip box, and aspectOverride uniforms in VolumeRenderer", async () => {
  expect(VOLUME_SHADER).toContain("u.renderMode == 1u");
  expect(VOLUME_SHADER).toContain("u.renderMode == 2u");
  expect(VOLUME_SHADER).toContain("transferOpacity");

  const canvas = Object.assign(document.createElement("canvas"), { width: 128, height: 128 });
  const renderer = await VolumeRenderer.create(canvas);
  const vol = Float32Array.from({ length: 64 }, (_, i) => i / 63);
  renderer.uploadVolume(vol, 4, 4, 4);
  renderer.uploadColormap(new Uint8Array(256 * 3));

  renderer.render(
    {
      colIndex: 1,
      rowIndex: 1,
      sliceIndex: 1,
      numCols: 4,
      numRows: 4,
      numSlices: 4,
      opacity: 0.8,
      brightness: 1.0,
      slicePlaneMask: 0,
      slicePlaneOpacity: 0,
      vmin: 0.1,
      vmax: 0.9,
      renderMode: "isosurface",
      thresholdFloor: 0.25,
      gamma: 1.6,
      isoLevel: 0.62,
      clipMin: [0.2, 0.1, 0.3],
      clipMax: [0.8, 0.9, 0.7],
    },
    DEFAULT_CAMERA,
    [0, 0, 0],
    { sliceStretch: 1, orthographic: false, aspectOverride: [1.0, 0.5, 0.75] },
  );

  expect(uniformWrites.length).toBeGreaterThan(0);
  const buf = uniformWrites[uniformWrites.length - 1];
  const f32 = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const u32 = new Uint32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  expect(f32[20]).toBeCloseTo(1.0, 4);
  expect(f32[21]).toBeCloseTo(0.5, 4);
  expect(f32[22]).toBeCloseTo(0.75, 4);
  expect(u32[50]).toBe(2); // isosurface
  expect(f32[51]).toBeCloseTo(0.25, 4);
  expect(f32[52]).toBeCloseTo(1.6, 4);
  expect(f32[53]).toBeCloseTo(0.62, 4);
  expect(f32[54]).toBeCloseTo(0.3, 4); // clipMinX (col)
  expect(f32[55]).toBeCloseTo(0.1, 4); // clipMinY (row)
  expect(f32[56]).toBeCloseTo(0.2, 4); // clipMinZ (slice)
  expect(f32[57]).toBeCloseTo(0.7, 4); // clipMaxX (col)
  expect(f32[58]).toBeCloseTo(0.9, 4); // clipMaxY (row)
  expect(f32[59]).toBeCloseTo(0.8, 4); // clipMaxZ (slice)
  renderer.dispose();
});

it("computes true physical aspect ratio and projects 3D center points accurately", () => {
  const aspect = computePhysicalAspect(128, 64, 16, [2.0, 0.5, 0.5], 1.0);
  // extents: X=64, Y=32, Z=32 -> [1, 0.5, 0.5]
  expect(aspect[0]).toBeCloseTo(1.0, 5);
  expect(aspect[1]).toBeCloseTo(0.5, 5);
  expect(aspect[2]).toBeCloseTo(0.5, 5);

  const centerProj = projectVolumePoint(7.5, 31.5, 63.5, [16, 64, 128], aspect, DEFAULT_CAMERA, 400, 400, false);
  expect(centerProj.visible).toBe(true);
  expect(centerProj.x).toBeCloseTo(200, 1);
  expect(centerProj.y).toBeCloseTo(200, 1);

  const orthoCenter = projectVolumePoint(7.5, 31.5, 63.5, [16, 64, 128], aspect, DEFAULT_CAMERA, 400, 400, true);
  expect(orthoCenter.x).toBeCloseTo(200, 1);
  expect(orthoCenter.y).toBeCloseTo(200, 1);
});

it("detects 3D atomic peaks accurately with sub-voxel refinement, clip box, dark flip polarity & auto floor", () => {
  const sites = [
    { slice: 4.3, row: 8.2, col: 8.1, amp: 1.0 },
    { slice: 4.1, row: 8.0, col: 17.4, amp: 0.85 },
    { slice: 9.2, row: 16.3, col: 12.2, amp: 0.45 },
  ];
  const vol = makeAtomicLatticeVolume(14, 26, 26, sites, 1.15);

  const floor = estimateAutoVacuumFloor(vol, 0.05, 1.1, 0, 1, false, false);
  expect(floor).toBeGreaterThanOrEqual(0.04);
  expect(floor).toBeLessThan(0.5);

  const detected = detectAtoms3D(vol, 14, 26, 26, {
    mode: "contrast",
    sensitivity: 0.65,
    minSpacingVox: "auto",
    classifySpecies: true,
    speciesCount: 2,
    voxelSizeA: [1.0, 1.0, 1.0],
  });
  expect(detected.markers.length).toBe(3);
  const sorted = [...detected.markers].sort((a, b) => a.col - b.col);
  expect(sorted[0].slice).toBeCloseTo(4.3, 0);
  expect(sorted[0].row).toBeCloseTo(8.2, 0);
  expect(sorted[0].col).toBeCloseTo(8.1, 0);
  expect(sorted[2].col).toBeCloseTo(17.4, 0);

  // Clip box excluding slice < 7 hides the first two sites
  const clipped = detectAtoms3D(vol, 14, 26, 26, {
    mode: "contrast",
    sensitivity: 0.65,
    clipMin: [0.5, 0, 0],
    clipMax: [1, 1, 1],
  });
  expect(clipped.markers.length).toBe(1);
  expect(clipped.markers[0].slice).toBeGreaterThan(7);

  // Dark / inverted volume with polarity="dark" recovers the same peaks
  const inverted = Float32Array.from(vol, (v) => -v);
  const darkDetected = detectAtoms3D(inverted, 14, 26, 26, {
    mode: "contrast",
    polarity: "dark",
    flip: true,
    sensitivity: 0.65,
  });
  expect(darkDetected.markers.length).toBe(3);
});

it("renders Show3DVolume multi-panel studio, switches render mode, detects atoms, and locks camera across panels", async () => {
  const model = new MockModel();
  act(() => {
    cleanup = show3dvolume.render({ model, el: container } as never) as (() => void) | undefined;
  });
  await flushMicrotasks();

  const root = container.querySelector(".show3dvolume-root");
  expect(root?.getAttribute("data-quantem-volume-webgpu")).toBe("true");
  expect(container.textContent).toContain("Ground Truth");
  expect(container.textContent).toContain("Reconstruction");

  // Switch render mode to MIP and back to Isosurface
  const mipBtn = container.querySelector('button[aria-label="MIP render mode"]') as HTMLButtonElement;
  expect(mipBtn).toBeTruthy();
  await act(async () => {
    mipBtn.click();
  });
  expect(model.get("render_mode")).toBe("mip");

  const isoBtn = container.querySelector('button[aria-label="Iso render mode"]') as HTMLButtonElement;
  expect(isoBtn).toBeTruthy();
  await act(async () => {
    isoBtn.click();
  });
  expect(model.get("render_mode")).toBe("isosurface");

  // Wheel event prevents browser scroll and changes ONLY camera distance (debounced commit)
  const panel0Canvas = container.querySelector('canvas[aria-label="Ground Truth 3D WebGPU volume canvas"]') as HTMLCanvasElement;
  expect(panel0Canvas).toBeTruthy();
  const openedAspect = computePhysicalAspect(24, 24, 12, [2.0, 0.5, 0.5], 1.0);
  const openingDistance = fitCameraDistance(openedAspect, { yaw: 0.55, pitch: 0.48, roll: 0 }, 1, true, 0.78);
  const initialWheelEvt = new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: -120 });
  await act(async () => {
    panel0Canvas.dispatchEvent(initialWheelEvt);
    panel0Canvas.dispatchEvent(new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: -60 }));
    await new Promise((r) => setTimeout(r, 220));
  });
  expect(initialWheelEvt.defaultPrevented).toBe(true);
  const camAfterWheel = (model.get("view_state") as { camera?: { distance?: number; yaw?: number; pitch?: number } }).camera;
  expect(typeof camAfterWheel?.distance).toBe("number");
  expect(camAfterWheel!.distance!).toBeLessThan(openingDistance);
  const yawBeforeDrag = camAfterWheel!.yaw!;
  const pitchBeforeDrag = camAfterWheel!.pitch!;
  expect(yawBeforeDrag).toBeCloseTo(0.55, 4);
  expect(pitchBeforeDrag).toBeCloseTo(0.48, 4);

  // Drag panel 0 canvas and verify view_state camera commits (shared across panels)
  uniformWrites.length = 0;
  await act(async () => {
    panel0Canvas.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, clientX: 100, clientY: 100, button: 0 }));
    window.dispatchEvent(new MouseEvent("pointermove", { clientX: 145, clientY: 118 }));
    window.dispatchEvent(new MouseEvent("pointerup", { clientX: 145, clientY: 118 }));
  });
  await flushMicrotasks();
  const cam = (model.get("view_state") as { camera?: { yaw?: number } }).camera;
  expect(typeof cam?.yaw).toBe("number");

  // Open Atoms popover & run Auto Detect Atoms
  const atomsMenuBtn = container.querySelector('button[aria-label="Atom detection and markers menu"]') as HTMLButtonElement;
  expect(atomsMenuBtn).toBeTruthy();
  await act(async () => {
    atomsMenuBtn.click();
  });
  const detectBtn = document.body.querySelector('button[aria-label="Run auto atom detection"]') as HTMLButtonElement;
  expect(detectBtn).toBeTruthy();
  await act(async () => {
    detectBtn.click();
  });
  const markers = model.get("markers") as { slice: number; row: number; col: number; panel?: number }[];
  expect(markers.length).toBeGreaterThanOrEqual(4);
  expect(markers.some((m) => m.panel === 0)).toBe(true);
  expect(markers.some((m) => m.panel === 1)).toBe(true);
});

it("computes exact 3D diff statistics and symmetric signed WebGPU r16float texel/uniform encoding", async () => {
  const a = new Float32Array([0, 2, -2, 4]);
  const b = new Float32Array([0, 4, -4, 0]);
  const signed = computeVolumeDiff(a, b, "signed");
  expect(Array.from(signed.data)).toEqual([0, 2, -2, -4]);
  expect(signed.maxAbs).toBeCloseTo(4, 6);
  expect(signed.mae).toBeCloseTo((0 + 2 + 2 + 4) / 4, 6);
  expect(signed.rmse).toBeCloseTo(Math.sqrt((0 + 4 + 4 + 16) / 4), 6);

  const absDiff = computeVolumeDiff(a, b, "abs");
  expect(Array.from(absDiff.data)).toEqual([0, 2, 2, 4]);

  const identical = computeVolumeDiff(a, a, "signed");
  expect(identical.rmse).toBe(0);
  expect(identical.pearsonR).toBeCloseTo(1, 6);

  const inverted = computeVolumeDiff(a, Float32Array.from(a, (v) => -v), "signed");
  expect(inverted.pearsonR).toBeCloseTo(-1, 6);

  const withNaN = computeVolumeDiff(new Float32Array([1, Number.NaN, 3]), new Float32Array([2, 5, 1]), "signed");
  expect(withNaN.count).toBe(2);
  expect(withNaN.data[1]).toBe(0);

  // Symmetric r16float upload stores exact 0.0 (0x0000), -maxAbs -> -1.0 (0xbc00), +maxAbs -> +1.0 (0x3c00)
  expect(VOLUME_SHADER).toContain("evalSignedDiff");
  expect(VOLUME_SHADER).toContain("u.signedDiff == 1u");
  const canvas = Object.assign(document.createElement("canvas"), { width: 64, height: 64 });
  const renderer = await VolumeRenderer.create(canvas);
  textureWrites.length = 0;
  renderer.uploadVolume(new Float32Array([0, 2, -2, -4, 4, 0, 1, -1]), 2, 2, 2, { symmetricMaxAbs: 4 });
  expect(renderer.getVolumeRange()).toEqual([-4, 4]);
  const uploaded = textureWrites[textureWrites.length - 1];
  const fp16Words = new Uint16Array(uploaded.buffer, uploaded.byteOffset, uploaded.byteLength / 2);
  expect(fp16Words[0]).toBe(0x0000);
  expect(fp16Words[3]).toBe(0xbc00);
  expect(fp16Words[4]).toBe(0x3c00);

  uniformWrites.length = 0;
  renderer.render(
    {
      colIndex: 0,
      rowIndex: 0,
      sliceIndex: 0,
      numCols: 2,
      numRows: 2,
      numSlices: 2,
      opacity: 0.75,
      brightness: 1.0,
      slicePlaneMask: 0,
      slicePlaneOpacity: 0,
      vmin: 0,
      vmax: 1,
      signedDiff: true,
    },
    DEFAULT_CAMERA,
    [0, 0, 0],
    { sliceStretch: 1, orthographic: false },
  );
  const buf = uniformWrites[uniformWrites.length - 1];
  const u32 = new Uint32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  expect(buf.byteLength).toBe(256);
  expect(u32[60]).toBe(1);
  renderer.dispose();
});

it("toggles 3D Diff panel in Show3DVolume, displays RMSE/r, switches Signed vs |B-A|, and orbits all panels in lockstep", async () => {
  const sites = [
    { slice: 4, row: 7, col: 7, amp: 1.0 },
    { slice: 8, row: 15, col: 15, amp: 0.9 },
  ];
  const volA = makeAtomicLatticeVolume(12, 24, 24, sites);
  const volB = Float32Array.from(volA, (v, i) => v * (i % 2 === 0 ? 1.15 : 0.85) + 0.02);
  const stacked = new Float32Array(volA.length * 2);
  stacked.set(volA, 0);
  stacked.set(volB, volA.length);
  const model = new MockModel({ volume_bytes: new DataView(stacked.buffer) });

  act(() => {
    cleanup = show3dvolume.render({ model, el: container } as never) as (() => void) | undefined;
  });
  await flushMicrotasks();

  expect(container.querySelector('[data-panel-diff="true"]')).toBeNull();
  const diffSwitch = container.querySelector('input[aria-label="Toggle 3D diff panel"]') as HTMLInputElement;
  expect(diffSwitch).toBeTruthy();

  await act(async () => {
    diffSwitch.click();
  });
  await flushMicrotasks();

  expect(model.get("show_diff")).toBe(true);
  const diffPanel = container.querySelector('[data-panel-diff="true"]') as HTMLElement;
  expect(diffPanel).toBeTruthy();
  expect(diffPanel.textContent).toContain("Diff");
  expect(diffPanel.textContent).toContain("RMSE");
  expect(diffPanel.textContent).toContain("r=");
  expect(diffPanel.querySelector('[title]')?.getAttribute("title")).toBe("Diff (Reconstruction − Ground Truth)");

  // Switch between Signed and |B-A|
  const absBtn = container.querySelector('button[aria-label="Absolute difference magnitude"]') as HTMLButtonElement;
  expect(absBtn).toBeTruthy();
  await act(async () => {
    absBtn.click();
  });
  await flushMicrotasks();
  expect(model.get("diff_mode")).toBe("abs");
  expect(diffPanel.textContent).toContain("|B−A|");
  expect(diffPanel.querySelector('[title]')?.getAttribute("title")).toBe("|Reconstruction − Ground Truth|");

  // Drag directly on the Diff canvas -> updates shared camera without breaking active_panel
  const diffCanvas = container.querySelector('canvas[aria-label="3D WebGPU diff volume canvas"]') as HTMLCanvasElement;
  expect(diffCanvas).toBeTruthy();
  const prevActive = model.get("active_panel");
  await act(async () => {
    diffCanvas.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, clientX: 80, clientY: 80, button: 0 }));
    window.dispatchEvent(new MouseEvent("pointermove", { clientX: 120, clientY: 96 }));
    window.dispatchEvent(new MouseEvent("pointerup", { clientX: 120, clientY: 96 }));
  });
  await flushMicrotasks();
  expect(model.get("active_panel")).toBe(prevActive);
  expect(typeof (model.get("view_state") as { camera?: { yaw?: number } }).camera?.yaw).toBe("number");
});

it("computes fitCameraDistance, diff alignment modes & clip ROI, icefire LUT, and anisotropic atom detection", () => {
  const cubeDist = fitCameraDistance([1, 1, 1], { yaw: 0.55, pitch: 0.48, roll: 0 }, 1, true, 0.78);
  const slabDist = fitCameraDistance([1, 1, 0.25], { yaw: 0.55, pitch: 0.48, roll: 0 }, 1, true, 0.78);
  const perspDist = fitCameraDistance([1, 1, 1], { yaw: 0.55, pitch: 0.48, roll: 0 }, 1, false, 0.78);
  expect(cubeDist).toBeGreaterThan(slabDist);
  expect(perspDist).toBeGreaterThan(cubeDist);

  // Align modes & ROI diff
  const a = new Float32Array(27);
  for (let i = 0; i < 27; i++) a[i] = Math.sin(i * 0.4) + 1.5;
  const shifted = Float32Array.from(a, (v) => v + 2.5);
  const resZeroMean = computeVolumeDiff(a, shifted, "signed", { align: "zero-mean" });
  expect(resZeroMean.rmse).toBeLessThan(1e-5);
  expect(resZeroMean.meanBias).toBeCloseTo(2.5, 4);

  const scaled = Float32Array.from(a, (v) => v * 3.0 - 1.2);
  const resGainOffset = computeVolumeDiff(a, scaled, "signed", { align: "gain-offset" });
  expect(resGainOffset.gainScale).toBeCloseTo(3.0, 3);
  expect(resGainOffset.rmse).toBeLessThan(1e-4);
  expect(resGainOffset.nrmse).toBeLessThan(1e-4);

  const roiDiff = computeVolumeDiff(a, scaled, "signed", {
    align: "raw",
    clipBounds: { shape: [3, 3, 3], min: [0, 0, 0], max: [0.65, 0.65, 0.65] },
  });
  expect(roiDiff.clipped).toBe(true);
  expect(roiDiff.count).toBe(8);

  const icefire = getDiffColormapLut("icefire");
  expect(icefire.length).toBe(256 * 3);

  // Anisotropic Z sigma + surface Z=0 preservation + plateau tie-break
  const surfSites = [
    { slice: 0, row: 10, col: 10, amp: 1.0 },
    { slice: 5, row: 18, col: 18, amp: 0.9 },
  ];
  const surfVol = makeAtomicLatticeVolume(10, 28, 28, surfSites);
  // Inject a 2x2 flat plateau at (5, 18, 18)
  const flatIdx = 5 * 28 * 28 + 18 * 28 + 18;
  surfVol[flatIdx] = 5.0;
  surfVol[flatIdx + 1] = 5.0;
  surfVol[flatIdx + 28] = 5.0;
  const det = detectAtoms3D(surfVol, 10, 28, 28, {
    mode: "contrast",
    sensitivity: 0.65,
    voxelSizeA: [2.0, 0.5, 0.5],
    minSpacingVox: 0,
  });
  expect(det.markers.some((m) => m.slice < 1.0)).toBe(true);
  expect(det.markers.filter((m) => Math.abs(m.slice - 5) < 1.5).length).toBe(1);
});

it("emits download:true in export_request and rotates orbit in rolled screen coordinates", async () => {
  const model = new MockModel({ export_enabled: true });
  act(() => {
    cleanup = show3dvolume.render({ model, el: container } as never) as (() => void) | undefined;
  });
  await flushMicrotasks();

  // Trigger Export -> Exact float32
  const exportBtn = container.querySelector('button[aria-label="Export 3D volume menu"]') as HTMLButtonElement;
  expect(exportBtn).toBeTruthy();
  await act(async () => {
    exportBtn.click();
  });
  const exactItem = Array.from(document.body.querySelectorAll('[role="menuitem"]')).find(
    (el) => el.textContent?.includes("Exact float32"),
  ) as HTMLElement | undefined;
  expect(exactItem).toBeTruthy();
  await act(async () => {
    exactItem!.click();
  });
  await flushMicrotasks();
  const reqRaw = model.get("export_request") as string;
  expect(reqRaw).toBeTruthy();
  const req = JSON.parse(reqRaw) as { encoding: string; download?: boolean };
  expect(req.encoding).toBe("full");
  expect(req.download).toBe(true);

  // Roll 90 deg CCW and verify horizontal drag rotates pitch rather than yaw
  const rollBtn = container.querySelector('button[aria-label="Roll 3D camera view counterclockwise 90 degrees"]') as HTMLButtonElement;
  await act(async () => {
    rollBtn.click();
  });
  const before = { ...(model.get("view_state") as { camera: { yaw: number; pitch: number; roll: number } }).camera };
  expect(before.roll).toBeCloseTo(Math.PI / 2, 4);

  const panel0Canvas = container.querySelector('canvas[aria-label="Ground Truth 3D WebGPU volume canvas"]') as HTMLCanvasElement;
  await act(async () => {
    panel0Canvas.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, clientX: 100, clientY: 100, button: 0 }));
    window.dispatchEvent(new MouseEvent("pointermove", { clientX: 160, clientY: 100 }));
    window.dispatchEvent(new MouseEvent("pointerup", { clientX: 160, clientY: 100 }));
  });
  await flushMicrotasks();
  const after = (model.get("view_state") as { camera: { yaw: number; pitch: number } }).camera;
  expect(Math.abs(after.yaw - before.yaw)).toBeLessThan(1e-4);
  expect(Math.abs(after.pitch - before.pitch)).toBeGreaterThan(0.1);
});

it("evaluates all 6 seamless preset choreographies and auto-plays when selecting an animation preset", async () => {
  expect(ANIMATION_PRESETS.length).toBe(6);
  const base = {
    camera: { ...DEFAULT_CAMERA, yaw: 0.55, pitch: 0.48, distance: 1.5 },
    clipMin: [0, 0, 0] as const,
    clipMax: [1, 1, 1] as const,
    isoLevel: 0.35,
    thresholdFloor: 0.12,
  };

  for (const meta of ANIMATION_PRESETS) {
    const f0 = evaluateAnimationPreset(meta.value, 0, base);
    const fQtr = evaluateAnimationPreset(meta.value, 0.25, base);
    const fMid = evaluateAnimationPreset(meta.value, 0.5, base);
    const f1 = evaluateAnimationPreset(meta.value, 1, base);
    expect(f1.clipMin).toEqual(f0.clipMin);
    expect(f1.clipMax).toEqual(f0.clipMax);
    expect(f1.isoLevel).toBeCloseTo(f0.isoLevel, 5);
    expect(f1.camera.distance).toBeCloseTo(f0.camera.distance, 5);
    const motionDelta =
      Math.abs(fQtr.camera.yaw - f0.camera.yaw) +
      Math.abs(fMid.camera.yaw - f0.camera.yaw) +
      Math.abs(fMid.clipMax[0] - f0.clipMax[0]) +
      Math.abs(fMid.isoLevel - f0.isoLevel);
    expect(motionDelta).toBeGreaterThan(0.05);
  }

  // Specific preset signatures
  expect(evaluateAnimationPreset("slice_sweep", 0.48, base).clipMax[0]).toBeLessThan(0.25);
  const cut = evaluateAnimationPreset("cutaway", 0.55, base);
  expect(cut.clipMax[0]).toBeLessThan(0.6);
  expect(cut.clipMin[1]).toBeGreaterThan(0.3);
  expect(evaluateAnimationPreset("iso_sculpt", 0.5, base).isoLevel).toBeGreaterThan(0.6);
  expect(Math.abs(evaluateAnimationPreset("rock", 0.25, base).camera.yaw - base.camera.yaw)).toBeCloseTo(0.52, 4);

  // Selecting "Z-Slice Sweep" in UI updates animation_preset and starts playback
  const model = new MockModel();
  act(() => {
    cleanup = show3dvolume.render({ model, el: container } as never) as (() => void) | undefined;
  });
  await flushMicrotasks();

  const animCombo = container.querySelector('[aria-label="Animation preset"]') as HTMLElement;
  expect(animCombo).toBeTruthy();
  await act(async () => {
    animCombo.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
  });
  const sweepOpt = Array.from(document.body.querySelectorAll('[role="option"]')).find(
    (el) => el.textContent?.includes("Z-Slice Sweep"),
  ) as HTMLElement | undefined;
  expect(sweepOpt).toBeTruthy();
  await act(async () => {
    sweepOpt!.click();
  });
  await flushMicrotasks();
  expect(model.get("animation_preset")).toBe("slice_sweep");
  expect(model.get("turntable")).toBe(true);
});

it("collapses all chrome on Hide and auto-hides controls during automatic showcase playback", async () => {
  vi.useFakeTimers();
  try {
    const model = new MockModel({ animation_preset: "orbit", auto_hide_controls: true });
    act(() => {
      cleanup = show3dvolume.render({ model, el: container } as never) as (() => void) | undefined;
    });
    await flushMicrotasks();

    // Hide collapses BOTH top Mode bar and bottom View bar
    expect(container.querySelector('button[aria-label="View tilted"]')).toBeTruthy();
    const hideBtn = container.querySelector('button[aria-label="Hide controls"]') as HTMLButtonElement;
    expect(hideBtn).toBeTruthy();
    await act(async () => {
      hideBtn.click();
    });
    await flushMicrotasks();
    expect(model.get("controls_collapsed")).toBe(true);
    expect(container.querySelector('button[aria-label="View tilted"]')).toBeNull();
    expect(container.querySelector('button[aria-label="3D render mode"]')).toBeNull();

    // Restore controls from floating stage corner pill
    const restoreBtn = container.querySelector('button[aria-label="Restore controls"]') as HTMLButtonElement;
    expect(restoreBtn).toBeTruthy();
    await act(async () => {
      restoreBtn.click();
    });
    await flushMicrotasks();
    expect(model.get("controls_collapsed")).toBe(false);
    expect(container.querySelector('button[aria-label="View tilted"]')).toBeTruthy();

    // Click unmistakable header Auto button -> starts "showcase" preset and auto-hides after 1.2 s
    const autoBtn = container.querySelector('button[aria-label="Play automatic showcase preset"]') as HTMLButtonElement;
    expect(autoBtn).toBeTruthy();
    await act(async () => {
      autoBtn.click();
    });
    await flushMicrotasks();
    expect(model.get("animation_preset")).toBe("showcase");
    expect(model.get("turntable")).toBe(true);

    // Advance timer past 1200 ms auto-hide threshold -> header + View bar collapse automatically
    await act(async () => {
      vi.advanceTimersByTime(1300);
    });
    await flushMicrotasks();
    expect(container.querySelector('button[aria-label="View tilted"]')).toBeNull();
    expect(container.querySelector('button[aria-label="Stop automatic showcase preset"]')).toBeNull();
    const floatingRestore = container.querySelector('button[aria-label="Restore controls"]') as HTMLButtonElement;
    expect(floatingRestore).toBeTruthy();

    // Clicking Pause in the floating corner pill restores full controls cleanly
    const floatingPause = container.querySelector('button[aria-label="Pause animation"]') as HTMLButtonElement;
    expect(floatingPause).toBeTruthy();
    await act(async () => {
      floatingPause.click();
    });
    await flushMicrotasks();
    expect(model.get("turntable")).toBe(false);
    expect(container.querySelector('button[aria-label="View tilted"]')).toBeTruthy();

    // Regression guard: single WIDGET_UI_FONT everywhere (zero inline monospace)
    const rootEl = container.querySelector(".show3dvolume-root") as HTMLElement;
    expect(rootEl).toBeTruthy();
    expect(getComputedStyle(rootEl).fontFamily).toContain("Segoe UI");
    const monoNodes = Array.from(rootEl.querySelectorAll("*")).filter((node) => {
      const ff = (node as HTMLElement).style?.fontFamily || "";
      return ff.toLowerCase().includes("monospace");
    });
    expect(monoNodes.length).toBe(0);
  } finally {
    vi.useRealTimers();
  }
});
