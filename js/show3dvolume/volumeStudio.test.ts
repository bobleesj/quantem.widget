import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const uniformWrites = vi.hoisted(() => [] as Uint8Array[]);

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
      writeTexture: vi.fn(),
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
  projectVolumePoint,
} = await import("../show3dslices/webgpu-volume");
const { detectAtoms3D, estimateAutoVacuumFloor } = await import("./atomDetect");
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
      cmap: "plasma",
      log_scale: false,
      flip: false,
      auto_contrast: true,
      vmin: null,
      vmax: null,
      image_vmin_pct: 0,
      image_vmax_pct: 100,
      render_mode: "alpha",
      threshold_floor: 0.08,
      volume_opacity: 0.75,
      gamma: 1.0,
      iso_level: 0.5,
      orthographic: false,
      show_colorbar: true,
      show_axes: true,
      show_clip_box: true,
      slice_stretch: 1.0,
      clip_z: [0, 1],
      clip_row: [0, 1],
      clip_col: [0, 1],
      view: "tilted",
      size: "medium",
      view_state: {},
      turntable: false,
      turntable_speed: 1.0,
      markers: [],
      show_markers: true,
      marker_size: 4.5,
      export_enabled: false,
      export_request: "",
      export_status: "",
      export_payload: new DataView(new ArrayBuffer(0)),
      export_payload_id: "",
      export_payload_filename: "",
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

  // Switch render mode to Isosurface
  const isoBtn = container.querySelector('button[aria-label="Iso render mode"]') as HTMLButtonElement;
  expect(isoBtn).toBeTruthy();
  await act(async () => {
    isoBtn.click();
  });
  expect(model.get("render_mode")).toBe("isosurface");

  // Drag panel 0 canvas and verify view_state camera commits (shared across panels)
  const panel0Canvas = container.querySelector('canvas[aria-label="Ground Truth 3D WebGPU volume canvas"]') as HTMLCanvasElement;
  expect(panel0Canvas).toBeTruthy();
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
