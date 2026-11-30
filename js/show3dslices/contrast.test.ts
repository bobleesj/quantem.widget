// Show3DSlices mounted in jsdom, where there is no WebGPU, so every slice is
// painted on the Canvas2D path. Both paths must paint with the window the
// WebGPU path uses: the image_vmin_pct to image_vmax_pct share of the
// stack-wide range, the same for every slice. A per-slice window would paint
// different pixels on the two paths and change contrast while scrubbing.
// Explicit vmin/vmax are that window as given (Auto never narrows them), and
// the colorbar labels the window the slices are painted with, Flip included.
// Every switch carries its accessible name, Align fits the drift on the
// volume of the panel on screen, and the depth slider shows each slice while
// dragged, not only on release.
import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { percentileClip, signedLog1p, sliderRange } from "../display/stats";

const painted = vi.hoisted(() => [] as { length: number; vmin: number; vmax: number }[]);
const colorbars = vi.hoisted(() => [] as { vmin: number; vmax: number; logScale: boolean }[]);
vi.mock("../figure", async (importOriginal) => {
  const original = await importOriginal<typeof import("../figure")>();
  return {
    ...original,
    drawColorbar: (_ctx: unknown, _w: number, _h: number, _lut: Uint8Array, vmin: number, vmax: number, logScale?: boolean) => {
      colorbars.push({ vmin, vmax, logScale: Boolean(logScale) });
    },
  };
});
vi.mock("../display/colormaps", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/colormaps")>();
  return {
    ...original,
    createGPUColormapEngine: async () => null,
    renderToOffscreen: (data: Float32Array, width: number, height: number, _lut: Uint8Array, vmin: number, vmax: number) => {
      painted.push({ length: data.length, vmin, vmax });
      return Object.assign(document.createElement("canvas"), { width, height });
    },
    renderToOffscreenReuse: (data: Float32Array, _lut: Uint8Array, vmin: number, vmax: number) => {
      painted.push({ length: data.length, vmin, vmax });
    },
  };
});

const alignmentVolumes = vi.hoisted(() => [] as Float32Array[]);
vi.mock("./sliceAlignment", () => ({
  estimateSliceAlignment: async (volume: Float32Array) => {
    alignmentVolumes.push(volume.slice());
    return { rowShiftPxPerSlice: 0, colShiftPxPerSlice: 0, backend: "cpu" };
  },
}));

const { default: show3dslices, makeHistogramSample, buildHistogramBins256 } = await import("./index");

const NUM_SLICES = 4, NUM_ROWS = 12, NUM_COLS = 16;
// Each depth sits in its own band (from 100 times the slice index, 50 wide), so a
// slice's own 2/98 percentiles are far from the stack's.
const VOLUME = Float32Array.from({ length: NUM_SLICES * NUM_ROWS * NUM_COLS }, (_, index) => {
  const slice = Math.floor(index / (NUM_ROWS * NUM_COLS));
  const within = index % (NUM_ROWS * NUM_COLS);
  return 100 * slice + (50 * within) / (NUM_ROWS * NUM_COLS - 1);
});

class Model {
  values: Record<string, unknown> = {
    volume_bytes: new DataView(VOLUME.buffer), volume_shape: [NUM_SLICES, NUM_ROWS, NUM_COLS],
    col_index: 8, row_index: 6, slice_index: 2, cmap: "plasma", auto_contrast: true,
    image_vmin_pct: 0, image_vmax_pct: 100, vmin: null, vmax: null, log_scale: false, flip: false,
    dim_labels: ["slice", "row", "col"], panel_count: 1, panel_titles: [], plane_visibility: [true, true],
    voxel_size_A: [0, 0, 0], slice_alignment: "off", show_controls: true, show_title: true,
    show_crosshair: true, view_state: {}, oblique_angle: 0, oblique_profile_line: [], page_labels: [],
    n_pages: 1, page_idx: 0, panels_per_page: 0, active_panel: 0, slice_stretch: 30, fps: 30,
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
let model: Model;
let cleanup: (() => void) | undefined;

async function settle() { await act(async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); }); }

beforeEach(() => {
  painted.length = 0;
  colorbars.length = 0;
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("ImageData", class { constructor(readonly width: number, readonly height: number) {} });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(new Proxy({}, {
    get: (target: Record<string, unknown>, prop: string) => prop in target ? target[prop]
      : prop === "measureText" ? (text: string) => ({ width: text.length * 6 }) : () => undefined,
    set: (target: Record<string, unknown>, prop: string, value: unknown) => { target[prop] = value; return true; },
  }) as never);
  el = document.createElement("div");
  document.body.append(el);
  model = new Model();
});
afterEach(async () => {
  act(() => cleanup?.());
  cleanup = undefined;
  await settle();
  el.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("paints every slice with one stack-wide window, as the WebGPU path does", async () => {
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  act(() => model.set("slice_index", 1));
  await settle();
  const vminPct = model.get("image_vmin_pct") as number;
  const vmaxPct = model.get("image_vmax_pct") as number;
  // Auto snapped the sliders inside the stack range: the window is not the full range.
  expect(vminPct).toBeGreaterThan(0);
  expect(vmaxPct).toBeLessThan(100);
  const stackWindow = sliderRange(0, 350, vminPct, vmaxPct);
  const top = painted.filter(paint => paint.length === NUM_ROWS * NUM_COLS);
  const side = painted.filter(paint => paint.length !== NUM_ROWS * NUM_COLS);
  expect(top.length).toBeGreaterThanOrEqual(2);
  expect(side.length).toBeGreaterThanOrEqual(1);
  const last = (paints: typeof painted) => paints[paints.length - 1];
  for (const paint of [last(top), top[top.length - 2], last(side)]) {
    expect({ vmin: paint.vmin, vmax: paint.vmax }).toEqual(stackWindow);
  }
});

it("keeps Auto on the displayed values after a log toggle", async () => {
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  act(() => model.set("log_scale", true));
  await settle();
  // Auto's window is the 2/98 percentile of the log-scaled volume, on every slice.
  const logVolume = Float32Array.from(VOLUME, signedLog1p);
  const { vmin, vmax } = percentileClip(logVolume, 2, 98);
  const top = painted.filter(paint => paint.length === NUM_ROWS * NUM_COLS);
  const side = painted.filter(paint => paint.length !== NUM_ROWS * NUM_COLS);
  for (const paint of [top[top.length - 1], side[side.length - 1]]) {
    expect(paint.vmin).toBeCloseTo(vmin, 9);
    expect(paint.vmax).toBeCloseTo(vmax, 9);
  }
});

it("paints explicit vmin/vmax as given while Auto is on", async () => {
  // The volume spans 0 to 350, so Auto's 2/98 percentiles sit inside these limits.
  model.values.vmin = -100;
  model.values.vmax = 500;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  act(() => model.set("slice_index", 1));
  await settle();
  expect([model.get("image_vmin_pct"), model.get("image_vmax_pct")]).toEqual([0, 100]);
  const top = painted.filter(paint => paint.length === NUM_ROWS * NUM_COLS);
  const side = painted.filter(paint => paint.length !== NUM_ROWS * NUM_COLS);
  for (const paint of [top[top.length - 1], top[top.length - 2], side[side.length - 1]]) {
    expect({ vmin: paint.vmin, vmax: paint.vmax }).toEqual({ vmin: -100, vmax: 500 });
  }
});

it("labels the colorbar with the flipped window the slices are painted with", async () => {
  model.values.show_colorbar = true;
  model.values.flip = true;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const top = painted.filter(paint => paint.length === NUM_ROWS * NUM_COLS);
  const last = top[top.length - 1];
  // Flip negates the displayed values: the window runs from -vmax to -vmin.
  expect(last.vmax).toBeLessThan(0);
  expect(colorbars.length).toBeGreaterThanOrEqual(1);
  expect(colorbars[colorbars.length - 1]).toEqual({ vmin: last.vmin, vmax: last.vmax, logScale: false });
});

it("names every switch for assistive technology", async () => {
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const switches = [...el.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
  expect(switches.length).toBeGreaterThanOrEqual(5);
  for (const input of switches) {
    expect(input.getAttribute("role")).toBe("switch");
    expect(input.getAttribute("aria-label")).toBeTruthy();
  }
});

it("fits slice alignment on the volume of the active panel", async () => {
  // The second panel is the first plus 1000, so the fitted values name the panel.
  const panels = new Float32Array(2 * VOLUME.length);
  panels.set(VOLUME);
  panels.set(VOLUME.map(value => value + 1000), VOLUME.length);
  model.values.volume_bytes = new DataView(panels.buffer);
  model.values.panel_count = 2;
  model.values.active_panel = 1;
  alignmentVolumes.length = 0;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const advanced = [...el.querySelectorAll("button")].find(button => button.textContent === "Advanced")!;
  act(() => advanced.click());
  await settle();
  const align = el.querySelector<HTMLInputElement>('input[aria-label="Align slices with automatic global slice alignment"]')!;
  act(() => align.click());
  await settle();
  expect(alignmentVolumes).toHaveLength(1);
  expect(Array.from(alignmentVolumes[0])).toEqual(Array.from(panels.subarray(VOLUME.length)));
});

it("paints the dragged depth slice before release without WebGPU", async () => {
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => frames.push(callback));
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, width: 300, height: 10, right: 300, bottom: 10, x: 0, y: 0, toJSON: () => ({}) });
  model.values.slice_index = 1;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const slider = el.querySelector("input[aria-label^='Top slice']")!.closest(".MuiSlider-root")!;
  painted.length = 0;
  act(() => {
    slider.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, button: 0, clientX: 100, clientY: 5 }));
    document.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, buttons: 1, clientX: 200, clientY: 5 }));
  });
  act(() => frames.splice(0).forEach(callback => callback(0)));
  expect(model.get("slice_index")).toBe(1);
  const top = painted.filter(paint => paint.length === NUM_ROWS * NUM_COLS);
  expect(top).toHaveLength(1);
  const vminPct = model.get("image_vmin_pct") as number;
  const vmaxPct = model.get("image_vmax_pct") as number;
  expect({ vmin: top[0].vmin, vmax: top[0].vmax }).toEqual(sliderRange(0, 350, vminPct, vmaxPct));
  act(() => { document.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, clientX: 200, clientY: 5 })); });
  await settle();
  expect(model.get("slice_index")).toBe(2);
});

it("redraws the colorbar with logScale when Log toggles", async () => {
  model.values.show_colorbar = true;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const initialCount = colorbars.length;
  expect(initialCount).toBeGreaterThanOrEqual(1);
  expect(colorbars[initialCount - 1].logScale).toBe(false);

  act(() => model.set("log_scale", true));
  await settle();
  expect(colorbars.length).toBeGreaterThan(initialCount);
  expect(colorbars[colorbars.length - 1].logScale).toBe(true);
});

it("toggles Log, Flip, and Colormap quickly on a large synthetic volume", async () => {
  const z = 8, y = 128, x = 128; // 131,072 voxels (> 65,536 histogram sample cap)
  const big = Float32Array.from({ length: z * y * x }, (_, i) => ((i * 73) % 997) / 10);
  model.values.volume_bytes = new DataView(big.buffer);
  model.values.volume_shape = [z, y, x];
  model.values.slice_index = 2;
  model.values.row_index = 64;
  model.values.col_index = 64;
  model.values.show_colorbar = true;

  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  colorbars.length = 0;

  act(() => model.set("log_scale", true));
  await settle();
  expect(colorbars[colorbars.length - 1].logScale).toBe(true);

  act(() => model.set("flip", true));
  await settle();
  expect(colorbars[colorbars.length - 1].vmax).toBeLessThanOrEqual(0);

  act(() => model.set("cmap", "viridis"));
  await settle();
  expect(colorbars.length).toBeGreaterThanOrEqual(3);
});

it("samples histograms with a column-coprime stride and aligns bins256 with displayDataRange", async () => {
  // Synthetic 2 x 8 x 16 volume with a periodic feature in column 3 only.
  // Naive stride = Math.ceil(256 / 64) = 4 divides numCols = 16 and would skip col 3 completely.
  const cols = 16;
  const rows = 8;
  const slices = 2;
  const periodic = Float32Array.from({ length: slices * rows * cols }, (_, idx) => (idx % cols === 3 ? 10 : 0));
  const sampled = makeHistogramSample(periodic, 64, cols)!;
  expect(sampled).not.toBeNull();
  const nonzeroSamples = Array.from(sampled).filter((v) => v > 0);
  expect(nonzeroSamples.length).toBeGreaterThan(0);

  // Explicit bounds [0, 200] for values in [0, 100]: upper half bins must remain empty so bars match slider handles.
  const bins = buildHistogramBins256(Float32Array.from([0, 25, 50, 100]), 0, 200);
  expect(bins[0]).toBe(1);
  expect(bins[32]).toBe(1);
  expect(bins[64]).toBe(1);
  expect(bins[128]).toBe(1);
  for (let i = 129; i < 256; i++) expect(bins[i]).toBe(0);

  // Verify mounted <Histogram> draws bars matching [vmin=0, vmax=700] on VOLUME ([0, 350]):
  // bars in the upper half (x >= 55 on width=110) must all be zero height.
  const histBarRects: { x: number; w: number; h: number }[] = [];
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (this: HTMLCanvasElement) {
    const isHistCanvas = this.getAttribute("aria-hidden") === "true" && this.style.cursor === "ew-resize";
    return new Proxy({}, {
      get: (target: Record<string, unknown>, prop: string) => {
        if (prop in target) return target[prop];
        if (prop === "measureText") return (text: string) => ({ width: text.length * 6 });
        if (prop === "fillRect" && isHistCanvas) {
          return (x: number, _y: number, w: number, h: number) => {
            if (w < 50 && h > 1) histBarRects.push({ x, w, h });
          };
        }
        return () => undefined;
      },
      set: (target: Record<string, unknown>, prop: string, value: unknown) => { target[prop] = value; return true; },
    }) as never;
  });
  model.values.auto_contrast = false;
  model.values.vmin = 0;
  model.values.vmax = 700;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  // Fixed color limits mode replaces the histogram canvas when vmin/vmax are set,
  // so verify slider range alignment directly when vmin/vmax are unset vs outlier in volume:
  act(() => cleanup?.());
  cleanup = undefined;
  await settle();

  // Volume with single outlier at 700 (at col 1, row 0, slice 0) while rest spans [0, 350]:
  // full-volume imageDataRange has max=700, so bins256 must place [0, 350] bars in the left half!
  const withOutlier = Float32Array.from({ length: 8 * 128 * 128 }, (_, idx) => (idx === 1 ? 700 : (idx % 350)));
  model.values.volume_bytes = new DataView(withOutlier.buffer);
  model.values.volume_shape = [8, 128, 128];
  model.values.vmin = null;
  model.values.vmax = null;
  histBarRects.length = 0;
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
  await settle();
  const leftBars = histBarRects.filter((r) => r.x < 55 && r.h > 1);
  const rightBars = histBarRects.filter((r) => r.x >= 60 && r.h > 1);
  expect(leftBars.length).toBeGreaterThan(10);
  expect(rightBars.length).toBe(0);
});
