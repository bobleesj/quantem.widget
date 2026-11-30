// Show3DSlices pointer and label behavior, mounted in jsdom (no WebGPU, so the
// slices paint on the Canvas2D path). A drag of the oblique cut's handle moves
// the cut once per pointer move, from one document listener bound once; a
// click on an FFT panel ends the pan even when the peak refinement after it
// fails; the Top slice counter and its slider name count slices from 1, every
// label spells the length unit px, and the FFT panels name the CPU FFT when
// they use it. A page saved with Align on opens aligned, and each page shows
// its own fit.
import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// Every slice the Canvas2D path paints, as the values it colours, and the canvases it painted.
const painted = vi.hoisted(() => [] as { data: Float32Array; width: number; height: number }[]);
const paintedCanvases = vi.hoisted(() => new WeakSet<object>());
vi.mock("../display/colormaps", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/colormaps")>();
  return {
    ...original,
    createGPUColormapEngine: async () => null,
    renderToOffscreen: (data: Float32Array, width: number, height: number) => {
      painted.push({ data: Float32Array.from(data), width, height });
      const canvas = Object.assign(document.createElement("canvas"), { width, height });
      paintedCanvases.add(canvas);
      return canvas;
    },
    renderToOffscreenReuse: (data: Float32Array, _lut: unknown, _vmin: number, _vmax: number, offscreen: HTMLCanvasElement) => {
      painted.push({ data: Float32Array.from(data), width: offscreen.width, height: offscreen.height });
      paintedCanvases.add(offscreen);
    },
  };
});
const peakRefinement = vi.hoisted(() => ({ findFFTPeakBrowser: vi.fn() }));
vi.mock("../display/geometry", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../display/geometry")>()),
  findFFTPeakBrowser: peakRefinement.findFFTPeakBrowser,
}));
const fftCalls = vi.hoisted(() => [] as { data: Float32Array; width: number; height: number }[]);
const wrappedFftSingletons = vi.hoisted(() => new WeakSet<object>());
vi.mock("../display/fft", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/fft")>();
  return {
    ...original,
    getDisplayFFT: async () => {
      const disp = await original.getDisplayFFT();
      if (!disp || wrappedFftSingletons.has(disp)) return disp;
      wrappedFftSingletons.add(disp);
      const origFft2d = disp.fft2D.bind(disp);
      disp.fft2D = async (real: Float32Array, imag: Float32Array, width: number, height: number, inverse?: boolean) => {
        fftCalls.push({ data: Float32Array.from(real), width, height });
        return origFft2d(real, imag, width, height, inverse);
      };
      return disp;
    },
    fft2d: (real: Float32Array, imag: Float32Array, width: number, height: number, inverse: boolean) => {
      fftCalls.push({ data: Float32Array.from(real), width, height });
      return original.fft2d(real, imag, width, height, inverse);
    },
  };
});

const { default: show3dslices } = await import("./index");
const { estimateSliceAlignment } = await import("./sliceAlignment");

const NUM_SLICES = 4, NUM_ROWS = 12, NUM_COLS = 16;
const VOLUME = Float32Array.from({ length: NUM_SLICES * NUM_ROWS * NUM_COLS }, (_, index) => Math.sin(index / 7) + (index % NUM_COLS) / NUM_COLS);

class Model {
  values: Record<string, unknown> = {
    volume_bytes: new DataView(VOLUME.buffer), volume_shape: [NUM_SLICES, NUM_ROWS, NUM_COLS],
    col_index: 8, row_index: 6, slice_index: 2, cmap: "plasma", auto_contrast: true,
    image_vmin_pct: 0, image_vmax_pct: 100, vmin: null, vmax: null, log_scale: false, flip: false,
    dim_labels: ["slice", "row", "col"], panel_count: 1, panel_titles: [], plane_visibility: [true, true],
    voxel_size_A: [0, 0, 0], slice_alignment: "off", show_controls: true, show_title: true,
    show_crosshair: true, view_state: {}, oblique_angle: 0, oblique_profile_line: [], page_labels: [],
    n_pages: 1, page_idx: 0, panels_per_page: 0, active_panel: 0, slice_stretch: 30, fps: 30, loop: false,
  };
  writes: string[] = [];
  listeners = new Map<string, Set<() => void>>();
  get(key: string) { return this.values[key]; }
  set(key: string, value: unknown) {
    this.writes.push(key);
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
function mount() {
  act(() => { cleanup = show3dslices.render({ model, el } as never) as (() => void) | undefined; });
}
function mouse(target: EventTarget, type: string, clientX: number, clientY: number, buttons = 1) {
  target.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, buttons, clientX, clientY }));
}
const slicePanel = () => el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3dslices-slice-0"]')!;

beforeEach(() => {
  fftCalls.length = 0;
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("ImageData", class { constructor(readonly width: number, readonly height: number) {} });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(new Proxy({}, {
    get: (target: Record<string, unknown>, prop: string) => prop in target ? target[prop]
      : prop === "measureText" ? (text: string) => ({ width: text.length * 6 }) : () => undefined,
    set: (target: Record<string, unknown>, prop: string, value: unknown) => { target[prop] = value; return true; },
  }) as never);
  // Every canvas sits at the page origin at its own pixel size, so client and canvas coordinates agree.
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const width = this instanceof HTMLCanvasElement ? this.width : 300;
    const height = this instanceof HTMLCanvasElement ? this.height : 10;
    return { left: 0, top: 0, width, height, right: width, bottom: height, x: 0, y: 0, toJSON: () => ({}) };
  });
  el = document.createElement("div");
  document.body.append(el);
  model = new Model();
  painted.length = 0;
});
afterEach(async () => {
  act(() => cleanup?.());
  cleanup = undefined;
  await settle();
  el.remove();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("coalesces oblique handle drags via rAF and commits once on release", async () => {
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    frames.push(callback);
    return frames.length;
  });
  mount();
  await settle();
  // 16 x 12 voxels on a 480 x 360 canvas (30 px per voxel); the default cut runs
  // along row 6 from column 1 to 14, so its start handle sits at (30, 180).
  const canvas = slicePanel();
  act(() => mouse(canvas, "mousedown", 30, 180));
  model.writes.length = 0;
  painted.length = 0;
  frames.length = 0;
  act(() => {
    mouse(canvas, "mousemove", 90, 120);
    mouse(document, "mousemove", 120, 60);
  });
  expect(model.writes.filter(key => key === "oblique_profile_line")).toHaveLength(0);
  expect(painted).toHaveLength(0);
  act(() => frames.splice(0).forEach(callback => callback(0)));
  // Only the side (oblique) panel previews inside rAF; the top panel is untouched.
  expect(painted).toHaveLength(1);
  expect(painted[0].height).toBe(NUM_SLICES);
  expect(model.writes.filter(key => key === "oblique_profile_line")).toHaveLength(0);
  act(() => mouse(document, "mouseup", 120, 60, 0));
  await settle();
  // Single model commit on release, placing the handle at column 4, row 2.
  expect(model.writes.filter(key => key === "oblique_profile_line")).toHaveLength(1);
  expect(model.get("oblique_profile_line")).toEqual([{ row: 2, col: 4 }, { row: 6, col: 14 }]);
});

it("binds the oblique drag listeners once, not on every render", async () => {
  mount();
  await settle();
  const added = vi.spyOn(document, "addEventListener");
  for (const cmap of ["viridis", "magma", "inferno"]) {
    act(() => model.set("cmap", cmap));
    await settle();
  }
  expect(added.mock.calls.filter(([type]) => type === "mousemove")).toHaveLength(0);
});

it("ends the FFT pan on a click whose peak refinement fails", async () => {
  model.values.show_fft = true;
  peakRefinement.findFFTPeakBrowser.mockRejectedValue(new Error("device lost"));
  vi.spyOn(console, "error").mockImplementation(() => {});
  mount();
  // The FFT panels compute after an 80 ms debounce; the click snaps to a peak of the cached magnitude.
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 250)); });
  const fft = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3dslices-fft-0"]')!;
  // Pressed and released before React commits, as automation and fast clicks deliver them.
  act(() => {
    mouse(fft, "mousedown", 100, 100);
    mouse(fft, "mouseup", 100, 100, 0);
  });
  await settle();
  expect(peakRefinement.findFFTPeakBrowser).toHaveBeenCalledOnce();
  // With no button held, moving over the FFT must not pan it.
  act(() => mouse(fft, "mousemove", 160, 100, 0));
  act(() => mouse(document, "mouseup", 160, 100, 0));
  await settle();
  const fftZooms = (model.get("view_state") as { fft_zooms?: { panX: number }[] }).fft_zooms;
  expect(fftZooms?.[0].panX ?? 0).toBe(0);
});

it("counts Top slices from 1 in the counter and the slider name", async () => {
  mount();
  await settle();
  const slider = el.querySelector<HTMLInputElement>("input[aria-label='Top slice 3 of 4']");
  expect(slider).not.toBeNull();
  const row = slider!.closest(".MuiSlider-root")!.parentElement!;
  expect(row.textContent).toBe("slice3/4");
  act(() => { model.set("loop", true); model.set("slice_index", 0); });
  await settle();
  expect(el.querySelector("input[aria-label='Loop range and current top slice (1 of 4, loop 1 to 4)']")).not.toBeNull();
});

it("spells the length unit px in every label", async () => {
  model.values.slice_alignment = "manual";
  model.values.show_fft = true;
  mount();
  await settle();
  const advanced = [...el.querySelectorAll("button")].find(button => button.textContent === "Advanced")!;
  act(() => advanced.click());
  await settle();
  const labels = [...el.querySelectorAll("[aria-label], [title]")].flatMap(node => [node.getAttribute("aria-label"), node.getAttribute("title")]);
  expect(labels.filter(label => label?.includes("Row shift per slice"))).toEqual(["Row shift per slice 0.000 px"]);
  expect(labels.filter(label => label && /pixels/.test(label))).toEqual([]);
});

it("names the CPU FFT on the FFT panels of a browser without WebGPU", async () => {
  model.values.show_fft = true;
  mount();
  await settle();
  const captions = [...el.querySelectorAll(".MuiTypography-caption")].map(node => node.textContent ?? "").filter(text => text.startsWith("FFT "));
  expect(captions).toEqual(["FFT Top (CPU fallback)", "FFT oblique 0.0° (CPU fallback)"]);
});

/** A one-voxel-wide column in every row that moves `lean` columns per slice: at col 6 + lean * slice. */
function leaningVolume(lean: number): Float32Array {
  return Float32Array.from({ length: NUM_SLICES * NUM_ROWS * NUM_COLS }, (_, index) => (
    index % NUM_COLS === 6 + lean * Math.floor(index / (NUM_ROWS * NUM_COLS)) ? 1 : 0
  ));
}

/** The side panel as last painted, one row of the default cut (row 6, columns 1 to 14) per slice. */
function sidePanelRows(): number[][] {
  const paint = [...painted].reverse().find(({ width, height }) => width === 14 && height === NUM_SLICES)!;
  return Array.from({ length: NUM_SLICES }, (_, slice) => Array.from(paint.data.subarray(slice * 14, (slice + 1) * 14)));
}

/** Two pages: the first leans +1 column per slice, the second -1. */
function twoLeaningPages(fits: object[]) {
  const pages = new Float32Array(2 * NUM_SLICES * NUM_ROWS * NUM_COLS);
  pages.set(leaningVolume(1));
  pages.set(leaningVolume(-1), NUM_SLICES * NUM_ROWS * NUM_COLS);
  Object.assign(model.values, {
    volume_bytes: new DataView(pages.buffer), panel_count: 2, n_pages: 2, panels_per_page: 1, page_labels: ["a", "b"],
    slice_alignment: "auto", slice_alignment_cached: true, row_shift_px_per_slice: 0, col_shift_px_per_slice: -1,
    panel_shifts_px_per_slice: fits,
  });
}

it("opens a leaning volume saved with Align on with its side panel straight", async () => {
  // Align's -1 px per slice, about the middle slice (1.5), lays every slice's column at col 7.5
  Object.assign(model.values, {
    volume_bytes: new DataView(leaningVolume(1).buffer), slice_alignment: "auto", slice_alignment_cached: true,
    row_shift_px_per_slice: 0, col_shift_px_per_slice: -1, panel_shifts_px_per_slice: [{ row: 0, col: -1 }],
  });
  mount();
  await settle();
  const rows = sidePanelRows();
  const straight = [0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0];  // columns 7 and 8 share it
  for (const row of rows) expect(row).toEqual(straight);
});

it("shows each page's own saved fit when the page changes", async () => {
  twoLeaningPages([{ row: 0, col: -1 }, { row: 0, col: 1 }]);
  mount();
  await settle();
  act(() => model.set("page_idx", 1));
  await settle();
  expect([model.get("row_shift_px_per_slice"), model.get("col_shift_px_per_slice")]).toEqual([0, 1]);
  // the second page's column (col 6 - slice) moved +1 px per slice: every slice at col 4.5
  for (const row of sidePanelRows()) expect(row).toEqual([0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  expect(model.writes).not.toContain("_slice_alignment_request");
});

it("fits a page with no saved fit when it opens, from that page's own volume", async () => {
  twoLeaningPages([{ row: 0, col: -1 }]);
  mount();
  await settle();
  act(() => model.set("page_idx", 1));
  const fits = () => model.get("panel_shifts_px_per_slice") as { row?: number; col?: number }[];
  for (let i = 0; i < 100 && fits().length < 2; i++) await settle();
  const own = await estimateSliceAlignment(leaningVolume(-1), NUM_COLS, NUM_ROWS, NUM_SLICES, null);
  expect(fits()).toEqual([{ row: 0, col: -1 }, { row: own.rowShiftPxPerSlice, col: own.colShiftPxPerSlice }]);
  expect([model.get("row_shift_px_per_slice"), model.get("col_shift_px_per_slice")]).toEqual([own.rowShiftPxPerSlice, own.colShiftPxPerSlice]);
});

it("redraws the slices it painted when the page opened, not blank copies", async () => {
  // Smooth redraws the panels from their painted copies without painting again. The reset run when a page opens
  // dropped those copies after the first paint, so the redraw drew a blank Top panel.
  const drawnFrom = new Map<HTMLCanvasElement, unknown>();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (this: HTMLCanvasElement) {
    const canvas = this;
    return new Proxy({}, {
      get: (target: Record<string, unknown>, prop: string) => prop in target ? target[prop]
        : prop === "drawImage" ? (source: unknown) => { drawnFrom.set(canvas, source); }
          : prop === "measureText" ? (text: string) => ({ width: text.length * 6 }) : () => undefined,
      set: (target: Record<string, unknown>, prop: string, value: unknown) => { target[prop] = value; return true; },
    }) as never;
  });
  // a fixed display range, as a saved report page has: nothing paints the slices again after they open
  Object.assign(model.values, { auto_contrast: false, vmin: 0, vmax: 2 });
  mount();
  await settle();
  act(() => model.set("smooth", true));
  await settle();
  expect(paintedCanvases.has(drawnFrom.get(slicePanel()) as object)).toBe(true);
  const side = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3dslices-slice-1"]')!;
  expect(paintedCanvases.has(drawnFrom.get(side) as object)).toBe(true);
});

it("coalesces Angle and Position slider drags via rAF and commits once on release", async () => {
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    frames.push(callback);
    return frames.length;
  });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    if (this instanceof HTMLCanvasElement) {
      return { left: 0, top: 0, width: this.width, height: this.height, right: this.width, bottom: this.height, x: 0, y: 0, toJSON: () => ({}) };
    }
    return { left: 0, top: 0, width: 300, height: 10, right: 300, bottom: 10, x: 0, y: 0, toJSON: () => ({}) };
  });
  mount();
  await settle();
  const angleSlider = el.querySelector("input[aria-label^='Oblique plane angle']")!.closest(".MuiSlider-root")!;
  model.writes.length = 0;
  painted.length = 0;
  frames.length = 0;
  act(() => {
    mouse(angleSlider, "mousedown", 75, 5);
    mouse(document, "mousemove", 120, 5);
    mouse(document, "mousemove", 150, 5);
  });
  expect(model.writes.filter(key => key === "oblique_angle" || key === "oblique_profile_line")).toHaveLength(0);
  act(() => frames.splice(0).forEach(callback => callback(0)));
  expect(painted).toHaveLength(1);
  expect(painted[0].height).toBe(NUM_SLICES);
  expect(model.writes.filter(key => key === "oblique_angle" || key === "oblique_profile_line")).toHaveLength(0);
  act(() => mouse(document, "mouseup", 150, 5, 0));
  await settle();
  expect(model.writes.filter(key => key === "oblique_angle")).toHaveLength(1);
  expect(model.get("oblique_angle") as number).toBeGreaterThan(0);

  const posSlider = el.querySelector("input[aria-label^='Oblique plane position']")!.closest(".MuiSlider-root")!;
  model.writes.length = 0;
  painted.length = 0;
  frames.length = 0;
  act(() => {
    mouse(posSlider, "mousedown", 100, 5);
    mouse(document, "mousemove", 200, 5);
  });
  expect(model.writes.filter(key => key === "oblique_profile_line")).toHaveLength(0);
  act(() => frames.splice(0).forEach(callback => callback(0)));
  expect(painted).toHaveLength(1);
  expect(model.writes.filter(key => key === "oblique_profile_line")).toHaveLength(0);
  act(() => mouse(document, "mouseup", 200, 5, 0));
  await settle();
  expect(model.writes.filter(key => key === "oblique_profile_line")).toHaveLength(1);
});

it("does not repaint slices or mutate model traits during pointer hover", async () => {
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    frames.push(callback);
    return frames.length;
  });
  mount();
  await settle();
  model.writes.length = 0;
  painted.length = 0;
  const canvas = slicePanel();
  act(() => {
    mouse(canvas, "mousemove", 60, 60, 0);
    mouse(canvas, "mousemove", 120, 90, 0);
  });
  act(() => frames.splice(0).forEach(callback => callback(0)));
  expect(model.writes).toEqual([]);
  expect(painted).toEqual([]);
});

it("skips Side FFT recomputation when only Z slice index changes and aligns Side FFT", async () => {
  Object.assign(model.values, {
    show_fft: true,
    volume_bytes: new DataView(leaningVolume(1).buffer),
    slice_alignment: "auto",
    slice_alignment_cached: true,
    row_shift_px_per_slice: 0,
    col_shift_px_per_slice: -1,
    panel_shifts_px_per_slice: [{ row: 0, col: -1 }],
  });
  mount();
  await settle();
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 300)); });
  await settle();
  // Initial compute runs Top (16x16) and aligned Side (16x4).
  const initialTop = fftCalls.filter(c => c.width === 16 && c.height === 16);
  const initialSide = fftCalls.filter(c => c.width === 16 && c.height === 4);
  expect(initialTop).toHaveLength(1);
  expect(initialSide).toHaveLength(1);
  // Every slice row in Side FFT should be straightened to columns 7 and 8 (values 0.5, 0.5)
  // along segment col 1..14 => indices 6, 7.
  const sideRow0 = Array.from(initialSide[0].data.subarray(0, 14));
  expect(sideRow0[6]).toBeCloseTo(0.5, 5);
  expect(sideRow0[7]).toBeCloseTo(0.5, 5);

  fftCalls.length = 0;
  act(() => model.set("slice_index", 1));
  await settle();
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 300)); });
  await settle();
  expect(fftCalls.filter(c => c.width === 16 && c.height === 16)).toHaveLength(1);
  expect(fftCalls.filter(c => c.width === 16 && c.height === 4)).toHaveLength(0);
});

it("keeps MUI Switch and Select controlled from initial mount with minimal traits", async () => {
  const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
  const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
  // Strip optional UI traits to simulate partial initial state.
  delete model.values.cmap;
  delete model.values.fft_colormap;
  delete model.values.fft_auto;
  delete model.values.show_fft;
  delete model.values.orthographic;
  delete model.values.smooth;
  delete model.values.flip;
  delete model.values.log_scale;
  delete model.values.show_colorbar;
  delete model.values.loop;
  delete model.values.boomerang;
  mount();
  await settle();
  act(() => {
    model.set("show_fft", true);
    model.set("fft_auto", false);
    model.set("fft_colormap", "viridis");
    model.set("cmap", "plasma");
    model.set("smooth", true);
    model.set("flip", true);
    model.set("log_scale", true);
    model.set("show_colorbar", true);
    model.set("orthographic", true);
    model.set("loop", true);
    model.set("boomerang", false);
  });
  await settle();
  const muiWarnings = [...errSpy.mock.calls, ...warnSpy.mock.calls]
    .map((args) => args.map(String).join(" "))
    .filter((msg) => /MUI:|controlled|out-of-range/i.test(msg));
  expect(muiWarnings).toEqual([]);
});

it("ignores non-primary pointerdown on Oblique Position slider, cleans up on pointercancel, and clears obliqueAngleBounds on canvas endpoint drag", async () => {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    if (this instanceof HTMLCanvasElement) {
      return { left: 0, top: 0, width: this.width, height: this.height, right: this.width, bottom: this.height, x: 0, y: 0, toJSON: () => ({}) };
    }
    return { left: 0, top: 0, width: 300, height: 10, right: 300, bottom: 10, x: 0, y: 0, toJSON: () => ({}) };
  });
  mount();
  await settle();

  // Right-click (button 2) on Oblique Position slider must not lock draggingRef.
  const posSlider = el.querySelector("input[aria-label^='Oblique plane position']")!.closest(".MuiSlider-root")!;
  act(() => {
    posSlider.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, cancelable: true, button: 2, clientX: 150, clientY: 5 }));
  });
  await settle();
  act(() => model.set("oblique_angle", 42));
  await settle();
  expect(el.querySelector("input[aria-label^='Oblique plane angle']")!.getAttribute("aria-label")).toContain("42 degrees");

  // pointercancel during trackSliderPress cleans up window listeners.
  const angleSlider = el.querySelector("input[aria-label^='Oblique plane angle']")!.closest(".MuiSlider-root")!;
  const removeSpy = vi.spyOn(window, "removeEventListener");
  act(() => {
    angleSlider.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, cancelable: true, button: 0, clientX: 100, clientY: 5 }));
    window.dispatchEvent(new MouseEvent("pointercancel", { bubbles: true, cancelable: true, clientX: 120, clientY: 5 }));
  });
  await settle();
  expect(removeSpy.mock.calls.some(([type]) => type === "pointercancel")).toBe(true);

  // Set obliqueAngleBounds via Angle slider outer thumb, then drag canvas endpoint handle -> clears bounds to 0..179.
  const angleThumbs = angleSlider.querySelectorAll<HTMLInputElement>("input[type='range']");
  expect(angleThumbs).toHaveLength(3);
  act(() => {
    mouse(angleSlider, "mousedown", 20, 5);
    mouse(document, "mouseup", 20, 5, 0);
  });
  await settle();
  // Move the lower bound thumb via React onChangeCommitted / slider input to restrict angleBounds, or trigger MUI thumb mousedown:
  const lowerThumb = angleSlider.querySelector<HTMLElement>(".MuiSlider-thumb[data-index='0']")!;
  act(() => {
    mouse(lowerThumb, "mousedown", 0, 5);
    mouse(document, "mousemove", 30, 5);
    mouse(document, "mouseup", 30, 5, 0);
  });
  await settle();
  const restrictedLabel = el.querySelector("input[aria-label^='Oblique plane angle']")!.getAttribute("aria-label")!;
  expect(restrictedLabel).not.toContain("within 0 to 179");

  const canvas = slicePanel();
  const seg = model.get("oblique_profile_line") as { row: number; col: number }[];
  const startX = seg[0].col * (canvas.width / NUM_COLS);
  const startY = seg[0].row * (canvas.height / NUM_ROWS);
  act(() => {
    mouse(canvas, "mousedown", startX, startY);
    mouse(document, "mousemove", 60, 60);
    mouse(document, "mouseup", 60, 60, 0);
  });
  await settle();
  expect(el.querySelector("input[aria-label^='Oblique plane angle']")!.getAttribute("aria-label")).toContain("within 0 to 179");
});
