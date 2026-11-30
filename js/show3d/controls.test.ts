// Show3D mounted in jsdom (no WebGPU, so the canvas paths run) against a model that records writes.
// The user stories: dragging a control writes its trait once, on release, not once per path or per step.
import { act } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// jsdom has no WebGPU, so the colormap engine is null (the canvas path) unless a test supplies one.
const gpuEngine = vi.hoisted(() => ({ current: null as unknown }));
vi.mock("../display/colormaps", async (importOriginal) => ({
  ...await importOriginal<typeof import("../display/colormaps")>(),
  createGPUColormapEngine: async () => gpuEngine.current,
}));

const { default: { render: renderShow3D } } = await import("./index");

// Mounting the whole widget in jsdom takes seconds on a loaded machine.
// GitHub's two-core runner ran these mounts up to 17 times slower than a workstation core (248 ms here, 4.4 s there),
// and the two-widget reorder test (1.2 s on one core here) passed 30 s there
vi.setConfig({ testTimeout: 120_000 });

const SIZE = 16;
const FRAMES = 4;

class TestImageData {
  constructor(readonly data: Uint8ClampedArray, readonly width: number, readonly height: number) {}
}

class Model {
  values: Record<string, unknown>;
  writes: [string, unknown][] = [];
  listeners = new Map<string, Set<() => void>>();
  constructor(overrides: Record<string, unknown> = {}) {
    const stack = Float32Array.from({ length: FRAMES * SIZE * SIZE }, (_, i) => Math.sin(i / 7) + (i % SIZE) / SIZE);
    this.values = {
      n_slices: FRAMES, width: SIZE, height: SIZE, n_panels: 1, slice_idx: 0, labels: [], title: "", dim_label: "Frame",
      _offline_float_stack: new DataView(stack.buffer), data_min: -1, data_max: 2, auto_vmins: [], auto_vmaxs: [],
      cmap: "gray", show_controls: true, controls_collapsed: false, show_title: true, fps: 30, loop: false,
      loop_start: 0, loop_end: -1, percentile_low: 0.5, percentile_high: 99.5, auto_contrast: false, link_contrast: true,
      link_panels: true, panel_cmaps: [], hidden_panels: [], selected_panels: [], panel_order: [], panel_titles: [],
      image_vmin_pct: 0, image_vmax_pct: 100, vmin_per_panel: [], vmax_per_panel: [], roi_list: [], roi_selected_idx: -1,
      profile_line: [], profile_width: 1, frame_rotations: [], image_rotation: 0, bookmarked_frames: [], playback_path: [],
      diff_mode: "off", avg_window: 1, compare_mode: "off", compare_pair: [0, 1], blink_fps: 2, denoise: "none",
      denoise_sigma: 4, denoise_bin: 1, denoise_modes: [], denoise_sigmas: [], denoise_bins: [], denoise_scope: "all",
      denoise_enabled: false, show_denoise: false, frequency_filter: "none", frequency_filter_enabled: false,
      frequency_filter_cutoff: 0.15, frequency_filter_center: 0.3, frequency_filter_width: 0.12, frequency_filter_modes: [],
      frequency_filter_cutoffs: [], frequency_filter_centers: [], frequency_filter_widths: [], frequency_filter_scope: "all",
      show_frequency_filter: false, show_fft: false, fft_layout: "bottom", fft_overlay_size: 0.35, fft_overlay_zoom: 1,
      fft_window: true, pixel_size: 0, pixel_unit: "px", show_scale_bar: true, show_panel_titles: true, panel_width_px: 0,
      columns: 4, panel_gap_px: 0, n_pages: 1, page_idx: 0, panels_per_page: 0, view_state: {},
      ...overrides,
    };
  }
  get(key: string) { return this.values[key]; }
  set(key: string, value: unknown) {
    this.values[key] = value;
    this.writes.push([key, value]);
    this.listeners.get(`change:${key}`)?.forEach(fn => fn());
  }
  save_changes = vi.fn();
  send = vi.fn();
  on(key: string, fn: () => void) {
    if (!this.listeners.has(key)) this.listeners.set(key, new Set());
    this.listeners.get(key)!.add(fn);
  }
  off(key: string, fn: () => void) { this.listeners.get(key)?.delete(fn); }
  /** Writes of `key` since the last call. */
  written(key: string): unknown[] {
    const values = this.writes.filter(([name]) => name === key).map(([, value]) => value);
    this.writes = this.writes.filter(([name]) => name !== key);
    return values;
  }
}

let el: HTMLDivElement;
let cleanup: (() => void) | undefined;
let unmountOthers: (() => void)[] = [];
// jsdom has no pointer capture; the ring's pointer path needs it.
const captured = new Set<number>();
const pointerCapture = {
  setPointerCapture(id: number) { captured.add(id); },
  hasPointerCapture(id: number) { return captured.has(id); },
  releasePointerCapture(id: number) { captured.delete(id); },
};

async function settle() { await act(async () => { for (let i = 0; i < 30; i++) await Promise.resolve(); }); }

async function mount(model: Model) {
  act(() => { cleanup = renderShow3D({ model, el } as never) as (() => void) | undefined; });
  await settle();
}

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("ImageData", TestImageData);
  vi.stubGlobal("createImageBitmap", (image: TestImageData) => Promise.resolve(Object.assign(image, { close() {} })));
  vi.stubGlobal("requestAnimationFrame", () => 0);
  vi.stubGlobal("cancelAnimationFrame", () => undefined);
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(new Proxy({}, {
    get: (target: Record<string, unknown>, prop: string) => prop in target ? target[prop]
      : prop === "measureText" ? (text: string) => ({ width: text.length * 6 })
        : prop === "getImageData" || prop === "createImageData" ? (...args: number[]) => new TestImageData(new Uint8ClampedArray(args[args.length - 2] * args[args.length - 1] * 4), args[args.length - 2], args[args.length - 1])
          : () => undefined,
    set: (target: Record<string, unknown>, prop: string, value: unknown) => { target[prop] = value; return true; },
  }) as never);
  Object.assign(Element.prototype, pointerCapture);
  captured.clear();
  el = document.createElement("div");
  document.body.append(el);
});
afterEach(async () => {
  gpuEngine.current = null;
  act(() => { for (const unmount of unmountOthers) unmount(); });
  unmountOthers = [];
  act(() => cleanup?.());
  cleanup = undefined;
  await settle();
  el.remove();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  for (const name of Object.keys(pointerCapture)) delete (Element.prototype as unknown as Record<string, unknown>)[name];
});

/**
 * A mouse drag as a browser delivers it: each pointer event, then its compatibility mouse event unless the
 * pointerdown was cancelled (the Pointer Events rule that keeps one gesture from running two handlers).
 */
function mouseDrag(target: Element, points: [number, number][], beforeRelease: () => void = () => {}) {
  const fire = (type: string, [clientX, clientY]: [number, number]) => {
    const pointer = new PointerEvent(type, { bubbles: true, cancelable: true, clientX, clientY, pointerId: 1,
      pointerType: "mouse", button: 0, buttons: type === "pointerup" ? 0 : 1 });
    act(() => { target.dispatchEvent(pointer); });
    return pointer;
  };
  let compatible = true;
  const mouse = (type: string, [clientX, clientY]: [number, number], mouseTarget: EventTarget) => {
    if (compatible) act(() => { mouseTarget.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true,
      clientX, clientY, button: 0, buttons: type === "mouseup" ? 0 : 1 })); });
  };
  compatible = !fire("pointerdown", points[0]).defaultPrevented;
  mouse("mousedown", points[0], target);
  for (const point of points.slice(1, -1)) {
    fire("pointermove", point);
    mouse("mousemove", point, document);
  }
  beforeRelease();
  fire("pointerup", points[points.length - 1]);
  mouse("mouseup", points[points.length - 1], document);
}

it("keeps a portrait stack at the requested panel width before and after rotation", async () => {
  const width = 16, height = 32;
  const frames = Float32Array.from({ length: FRAMES * width * height }, (_, i) => Math.sin(i / 7));
  const model = new Model({
    width, height, panel_width_px: 300,
    _offline_float_stack: new DataView(frames.buffer),
  });
  await mount(model);
  const canvas = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3d-image"]')!;
  expect([canvas.width, canvas.height]).toEqual([300, 600]);
  act(() => model.set("image_rotation", 1));
  await settle();
  expect([canvas.width, canvas.height]).toEqual([300, 150]);
  expect(model.get("_offline_float_stack")).toBeInstanceOf(DataView);
  expect((model.get("_offline_float_stack") as DataView).buffer).toBe(frames.buffer);
});

it("commits one frequency cutoff, where the ring is released, for a mouse drag of the FFT ring", async () => {
  const model = new Model({ show_fft: true, frequency_filter: "lowpass", frequency_filter_enabled: true, frequency_filter_cutoff: 0.3 });
  await mount(model);
  const ring = el.querySelector(".quantem-frequency-filter-ring")!;
  vi.spyOn(ring.parentElement!, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, width: 200, height: 200 } as DOMRect);
  model.writes = [];
  // the ring's radius is the cutoff as a fraction of Nyquist, the half side of the FFT (100 px)
  mouseDrag(ring, [[130, 100], [150, 100], [160, 100], [170, 100]]);
  await settle();
  expect(model.written("frequency_filter_cutoff")).toEqual([0.7]);
});

/** A mouse drag of the MUI slider whose hidden input has `label`, on a track 0 to 100 px wide. */
function dragSlider(label: string, positions: number[], betweenMoves: () => void = () => {}) {
  const root = el.querySelector(`input[aria-label="${label}"]`)!.closest(".MuiSlider-root")!;
  vi.spyOn(root, "getBoundingClientRect").mockReturnValue({ left: 0, width: 100, top: 0, height: 10, bottom: 10, right: 100 } as DOMRect);
  const mouse = (type: string, clientX: number, target: EventTarget) => act(() => {
    target.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, clientX, clientY: 5, button: 0, buttons: type === "mouseup" ? 0 : 1 }));
  });
  mouse("mousedown", positions[0], root);
  for (const position of positions.slice(1)) {
    mouse("mousemove", position, document);
    betweenMoves();
  }
  mouse("mouseup", positions[positions.length - 1], document);
}

it("commits the band-pass width once, on release, not at every drag step", async () => {
  const model = new Model({ frequency_filter: "bandpass", frequency_filter_enabled: true, show_frequency_filter: true });
  await mount(model);
  model.writes = [];
  dragSlider("Band-pass width as fraction of Nyquist", [20, 30, 40, 60]);
  await settle();
  // 60 % of the 0.01 to 1 track, on the 0.005 step
  expect(model.written("frequency_filter_width")).toEqual([0.605]);
});

it("keeps the current frame while a loop end is dragged", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const model = new Model({ n_slices: FRAMES, loop: true, loop_start: 0, loop_end: 3, slice_idx: 2 });
  await mount(model);
  model.writes = [];
  // the start thumb (frame 0) moves to frame 1; the current frame (2) must not be re-sent mid-drag
  const root = el.querySelector('input[aria-label^="Loop range and current"]')!.closest(".MuiSlider-root")!;
  const start = root.querySelector('.MuiSlider-thumb[data-index="0"]')!;
  vi.spyOn(root, "getBoundingClientRect").mockReturnValue({ left: 0, width: 90, top: 0, height: 10, bottom: 10, right: 90 } as DOMRect);
  mouseDrag(start, [[1, 5], [32, 5], [32, 5]], () => {
    act(() => { vi.advanceTimersByTime(1000); });
    expect(model.written("loop_start")).toEqual([1]);
    expect(model.written("slice_idx")).toEqual([]);
  });
  expect(model.get("slice_idx")).toBe(2);
});

it("marks More as active while denoise is on with its settings row closed", async () => {
  const model = new Model({ denoise: "gaussian", denoise_enabled: true, show_denoise: false });
  await mount(model);
  const more = el.querySelector('button[aria-label="More tools"]')!;
  const badge = more.parentElement!.querySelector(".MuiBadge-badge")!;
  expect(badge.textContent).toBe("1");
  expect(badge.classList.contains("MuiBadge-invisible")).toBe(false);
});

it("resizes a ROI by the distance the pointer moved from the press, not to the press point", async () => {
  const size = 256;
  const stack = new Float32Array(FRAMES * size * size).fill(1);
  const model = new Model({
    width: size, height: size, _offline_float_stack: new DataView(stack.buffer), roi_active: true, roi_selected_idx: 0,
    roi_list: [{ row: 128, col: 128, shape: "square", radius: 40, radius_inner: 5, width: 80, height: 80 }],
  });
  vi.spyOn(HTMLCanvasElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLCanvasElement) {
    return { left: 0, top: 0, width: this.width, height: this.height, right: this.width, bottom: this.height } as DOMRect;
  });
  await mount(model);
  const canvas = el.querySelector('canvas[data-quantem-scientific-output="show3d-image"]') as HTMLCanvasElement;
  const pixel = canvas.width / size;  // canvas pixels per image pixel
  const mouse = (type: string, col: number) => act(() => {
    canvas.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, clientX: col * pixel, clientY: 128 * pixel, button: 0, buttons: 1 }));
  });
  model.writes = [];
  // press 3 px inside the right edge of the square (half side 40), inside the resize band
  mouse("mousedown", 165);
  mouse("mousemove", 165);
  mouse("mousemove", 168);
  mouse("mouseup", 168);
  await settle();
  const radii = model.written("roi_list").map((list) => (list as { radius: number }[])[0].radius);
  expect(radii).toEqual([40, 43]);
});

it("releases every GPU slot of a replaced stack, the moving-average slot included", async () => {
  // A recording engine: the resident frames and the moving average fill slots, a new stack must free them.
  const filled = new Set<number>();
  const released = new Set<number>();
  gpuEngine.current = new Proxy({
    uploadData: (slot: number) => { filled.add(slot); },
    averageResidentSlotsInto: (slot: number) => { filled.add(slot); return true; },
    releaseSlot: (slot: number) => { released.add(slot); },
    waitForSubmittedWork: async () => {},
  } as Record<string, unknown>, {
    // every other method is a no-op; "then" stays undefined so the engine is not taken for a promise
    get: (target, prop: string) => prop === "then" ? undefined : target[prop] ?? (() => undefined),
  });
  const model = new Model({ avg_window: 2 });
  await mount(model);
  // the upload yields to the browser between frames
  for (let i = 0; i < 4; i++) {
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)); });
    await settle();
  }
  expect([...filled].sort()).toEqual([0, 1, 2, 3, FRAMES]);
  const stack = Float32Array.from({ length: FRAMES * SIZE * SIZE }, (_, i) => Math.cos(i / 5));
  act(() => model.set("_offline_float_stack", new DataView(stack.buffer)));
  await settle();
  expect([...released].sort()).toEqual([...filled].sort());
});

it("lays out panels that share one source frame by num_panel_cols, not by width / n_panels", async () => {
  // Show3D(stack, stack, stack) sends one frame of `width` columns for three slots. width / n_panels, the
  // fallback for a concatenated frame, is a third of a panel there, so only num_panel_cols gives the layout.
  await mount(new Model({ n_panels: 3, shared_panel_source: true, num_panel_cols: SIZE, columns: 3 }));
  const image = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3d-image"]')!;
  expect(image.width / image.height).toBeCloseTo(3, 1);
});

it("leaves a settled multi-panel histogram idle until the frame changes", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const schedule = vi.spyOn(window, "setTimeout");
  const model = new Model({
    n_panels: 3, width: 3 * SIZE, num_panel_cols: SIZE, columns: 3,
    _offline_float_stack: new DataView(new Float32Array(FRAMES * SIZE * 3 * SIZE).fill(1).buffer),
  });
  await mount(model);
  await act(async () => { await vi.advanceTimersByTimeAsync(64); });
  const histogramSchedules = () => schedule.mock.calls.filter(([, delay]) => delay === 32).length;
  const settledSchedules = histogramSchedules();
  expect(settledSchedules).toBeGreaterThan(0);
  await act(async () => { await vi.advanceTimersByTimeAsync(96); });
  expect(histogramSchedules()).toBe(settledSchedules);
  act(() => model.set("slice_idx", 1));
  await settle();
  expect(histogramSchedules()).toBeGreaterThan(settledSchedules);
});

it("reorders a panel among its own widget's panels when another Show3D on the page is also reordering", async () => {
  // Two three-panel widgets, both in reorder mode. Panel 1 of the first is dropped in a gap below its row,
  // nearest its own panel 3 but nearer still the second widget's panel 1.
  const packed = (frames: number) => new DataView(new Float32Array(frames * SIZE * 3 * SIZE).fill(1).buffer);
  const options = { n_panels: 3, width: 3 * SIZE, num_panel_cols: SIZE, _offline_float_stack: packed(FRAMES), columns: 3 };
  const first = new Model(options);
  const second = new Model(options);
  const secondEl = document.createElement("div");
  document.body.append(secondEl);
  await mount(first);
  // num_panel_cols is the image columns of one panel: three square panels in one row
  const image = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3d-image"]')!;
  expect(image.width / image.height).toBeCloseTo(3, 1);
  act(() => {
    const unmount = renderShow3D({ model: second, el: secondEl } as never) as () => void;
    unmountOthers.push(() => { unmount(); secondEl.remove(); delete (document as unknown as Record<string, unknown>).elementsFromPoint; });
  });
  await settle();
  for (const root of [el, secondEl]) act(() => (root.querySelector('button[aria-label="Reorder panels"]') as HTMLElement).click());
  await settle();
  const panels = (root: Element) => [...root.querySelectorAll<HTMLElement>("[data-show3d-reorder-panel]")];
  const place = (panel: HTMLElement, left: number, top: number) => vi.spyOn(panel, "getBoundingClientRect")
    .mockReturnValue({ left, top, width: 100, height: 100, right: left + 100, bottom: top + 100 } as DOMRect);
  panels(el).forEach((panel, slot) => place(panel, 110 * slot, 0));
  panels(secondEl).forEach((panel, slot) => place(panel, 330 + 110 * slot, 300));
  // the pointer is over neither widget's panels (jsdom has no hit testing)
  Object.assign(document, { elementsFromPoint: () => [] });
  const dragged = panels(el)[0];
  const pointer = (type: string, clientX: number, clientY: number) => act(() => {
    dragged.dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true, clientX, clientY, pointerId: 1, button: 0 }));
  });
  first.writes = [];
  pointer("pointerdown", 50, 50);
  pointer("pointermove", 330, 290);
  pointer("pointerup", 330, 290);
  await settle();
  expect(first.written("panel_order")).toEqual([[1, 2, 0]]);
});

/** Two Gaussian blobs and a weak lattice on a size x size frame, moved by (rowShift, colShift) px. */
function blobs(size: number, rowShift: number, colShift: number): Float32Array {
  return Float32Array.from({ length: size * size }, (_, index) => {
    const row = Math.floor(index / size) - rowShift;
    const col = (index % size) - colShift;
    return 100 * Math.exp(-((row - size * 0.4) ** 2 + (col - size * 0.55) ** 2) / 40)
      + 60 * Math.exp(-((row - size * 0.7) ** 2 + (col - size * 0.3) ** 2) / 15)
      + 20 * Math.sin(col * 0.7) * Math.cos(row * 0.45);
  });
}

it("opens a stack saved with Sub-pixel align on aligned, without pressing Align", async () => {
  // Frame 2 is frame 1 moved by (-5, +4) px: the shift that lays it back on frame 1 is (+5, -4).
  const size = 64;
  const stack = new Float32Array(FRAMES * size * size);
  [[0, 0], [3, -2], [-5, 4], [2.5, -1.5]].forEach(([row, col], frame) => stack.set(blobs(size, row, col), frame * size * size));
  const model = new Model({
    width: size, height: size, _offline_float_stack: new DataView(stack.buffer),
    subpixel_align_enabled: true, subpixel_align_reference: 0, slice_idx: 2,
  });
  await mount(model);
  act(() => (el.querySelector('button[aria-label="More tools"]') as HTMLElement).click());
  const status = () => [...document.body.querySelectorAll("p")].map((node) => node.textContent ?? "").find((text) => text.startsWith("Aligned to frame 1"));
  // the CPU FFT path resolves through promises alone
  for (let i = 0; i < 100 && !status(); i++) await settle();
  const [row, col] = (status()?.match(/current row (-?[\d.]+) px, col (-?[\d.]+) px/) ?? []).slice(1).map(Number);
  expect(Math.abs(row - 5)).toBeLessThan(0.3);
  expect(Math.abs(col + 4)).toBeLessThan(0.3);
  expect([...document.body.querySelectorAll("button")].some((button) => button.textContent === "Re-align")).toBe(true);
});

it("opens a saved profile line with Profile on and its plot, and keeps Profile off once turned off", async () => {
  const model = new Model({ profile_line: [{ row: 8, col: 1 }, { row: 8, col: 14 }], profile_width: 3 });
  await mount(model);
  const profileSwitch = () => el.querySelector<HTMLInputElement>('input[aria-label="Toggle line intensity profile tool"]')!;
  const plot = () => el.querySelector('canvas[aria-label="Line intensity profile along the drawn line"]');
  expect(profileSwitch().checked).toBe(true);
  expect(plot()).not.toBeNull();
  act(() => profileSwitch().click());
  await settle();
  act(() => model.set("slice_idx", 2));
  await settle();
  expect(profileSwitch().checked).toBe(false);
  expect(model.get("profile_line")).toEqual([{ row: 8, col: 1 }, { row: 8, col: 14 }]);
  // a new line from Python shows again
  act(() => model.set("profile_line", [{ row: 2, col: 2 }, { row: 12, col: 12 }]));
  await settle();
  expect(profileSwitch().checked).toBe(true);
  expect(plot()).not.toBeNull();
});

it("writes the frame's label above a single panel and follows the frame", async () => {
  const model = new Model({ labels: ["start", "probe held, 10 free modes", "kernel", "no kernel"], slice_idx: 1 });
  await mount(model);
  const shown = () => el.querySelector("[data-show3d-frame-label]")?.textContent;
  expect(shown()).toBe("probe held, 10 free modes");
  act(() => model.set("slice_idx", 3));
  await settle();
  expect(shown()).toBe("no kernel");
  // the longest label holds the line's height, so the image does not move as shorter labels play
  expect(el.querySelector("[data-show3d-frame-label]")!.previousElementSibling!.textContent).toBe("probe held, 10 free modes");
});

it("shows physical depth extent and dim_label in the Kymograph panel header and y-axis", async () => {
  const model = new Model({
    n_slices: 20,
    width: 16,
    height: 16,
    _offline_float_stack: new DataView(new Float32Array(20 * 16 * 16).buffer),
    profile_line: [{ row: 8, col: 1 }, { row: 8, col: 14 }],
    dim_label: "Depth",
    dim_sampling: 25,
    dim_unit: "A",
  });
  await mount(model);
  const kymoSwitch = el.querySelector<HTMLInputElement>('input[aria-label="Toggle kymograph space-time panel"]')!;
  act(() => { kymoSwitch.click(); });
  await settle();
  const bodyText = el.textContent ?? "";
  expect(bodyText).toContain("20×14 · 50.0 nm");
  expect(bodyText).toContain("depth (Å), 25.00/frame");
});

it("commits profile_line once on mouseup when dragging a profile endpoint", async () => {
  const model = new Model({
    panel_width_px: 160,
    profile_line: [{ row: 2, col: 2 }, { row: 2, col: 14 }],
  });
  await mount(model);
  const kymoSwitch = el.querySelector<HTMLInputElement>('input[aria-label="Toggle kymograph space-time panel"]')!;
  act(() => { kymoSwitch.click(); });
  await settle();
  const canvas = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3d-image"]')!;
  const rect = { left: 0, top: 0, width: 160, height: 160, right: 160, bottom: 160 } as DOMRect;
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue(rect);
  vi.spyOn(canvas.parentElement!, "getBoundingClientRect").mockReturnValue(rect);
  model.writes = [];
  const fireMouse = (type: string, clientX: number, clientY: number) => act(() => {
    canvas.dispatchEvent(new MouseEvent(type, {
      bubbles: true, cancelable: true, clientX, clientY, button: 0, buttons: type === "mouseup" ? 0 : 1,
    }));
  });
  fireMouse("mousedown", 140, 20);
  fireMouse("mousemove", 120, 40);
  fireMouse("mousemove", 100, 60);
  expect(model.written("profile_line")).toEqual([]);
  fireMouse("mousemove", 80, 100);
  fireMouse("mouseup", 80, 100);
  await settle();
  const writes = model.written("profile_line");
  expect(writes).toHaveLength(1);
  expect(writes[0]).toEqual([{ row: 2, col: 2 }, { row: 10, col: 8 }]);
});

it("decouples shrunk side-by-side controls into an uncrushed full-width band with min widths", async () => {
  const model = new Model({
    panel_width_px: 220,
    profile_line: [{ row: 2, col: 2 }, { row: 2, col: 14 }],
  });
  await mount(model);
  const kymoSwitch = el.querySelector<HTMLInputElement>('input[aria-label="Toggle kymograph space-time panel"]')!;
  act(() => { kymoSwitch.click(); });
  await settle();
  const decoupled = el.querySelector<HTMLElement>('[data-show3d-decoupled-controls="true"]');
  expect(decoupled).not.toBeNull();
  expect(parseFloat(getComputedStyle(decoupled!).maxWidth)).toBeGreaterThanOrEqual(740);
  const mainControls = decoupled!.querySelector<HTMLElement>('[data-show3d-controls="true"]');
  expect(mainControls).not.toBeNull();
  expect(parseFloat(getComputedStyle(mainControls!).maxWidth)).toBeGreaterThanOrEqual(740);
});

it("computes standalone ROI intensity curve from a browser-resident stack", async () => {
  const w = 16;
  const h = 16;
  const frames = 4;
  const stack = new Float32Array(frames * w * h);
  for (let f = 0; f < frames; f++) {
    stack.fill((f + 1) * 5, f * w * h, (f + 1) * w * h);
  }
  const model = new Model({
    width: w,
    height: h,
    n_slices: frames,
    _offline_float_stack: new DataView(stack.buffer),
    roi_active: true,
    roi_selected_idx: 0,
    roi_list: [{ row: 8, col: 8, shape: "circle", radius: 3, radius_inner: 1, width: 6, height: 6 }],
  });
  await mount(model);
  await settle();
  const roiCanvas = el.querySelector<HTMLCanvasElement>('canvas[aria-label="ROI mean intensity over frames"]');
  expect(roiCanvas).not.toBeNull();
});

it("shows column snap dropdown when Profile is active and snaps off-center endpoints onto lattice peaks", async () => {
  const size = 48;
  const stack = new Float32Array(2 * size * size);
  const p0 = { row: 16, col: 16 };
  const p1 = { row: 32, col: 32 };
  for (let f = 0; f < 2; f++) {
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const d0 = (r - p0.row) ** 2 + (c - p0.col) ** 2;
        const d1 = (r - p1.row) ** 2 + (c - p1.col) ** 2;
        const d2 = (r - 16) ** 2 + (c - 32) ** 2;
        const d3 = (r - 32) ** 2 + (c - 16) ** 2;
        stack[f * size * size + r * size + c] =
          10 * Math.exp(-d0 / 4.5) +
          10 * Math.exp(-d1 / 4.5) +
          10 * Math.exp(-d2 / 4.5) +
          10 * Math.exp(-d3 / 4.5);
      }
    }
  }
  const model = new Model({
    width: size,
    height: size,
    n_slices: 2,
    _offline_float_stack: new DataView(stack.buffer),
    profile_line: [{ row: 14.4, col: 17.3 }, { row: 33.2, col: 30.8 }],
  });
  await mount(model);
  const snapBtn = el.querySelector<HTMLButtonElement>('button[aria-label="Column snap options"]')!;
  expect(snapBtn).not.toBeNull();
  expect(snapBtn.textContent).toContain("Snap");

  act(() => { snapBtn.click(); });
  await settle();
  const snapToggle = document.querySelector<HTMLInputElement>('input[aria-label="Toggle snap to atomic columns"]')!;
  expect(snapToggle).not.toBeNull();

  model.writes = [];
  act(() => { snapToggle.click(); });
  await settle();

  const writes = model.written("profile_line");
  expect(writes.length).toBeGreaterThanOrEqual(1);
  const snapped = writes[writes.length - 1] as { row: number; col: number }[];
  expect(Math.hypot(snapped[0].row - p0.row, snapped[0].col - p0.col)).toBeLessThan(0.3);
  expect(Math.hypot(snapped[1].row - p1.row, snapped[1].col - p1.col)).toBeLessThan(0.3);
});

it("applies overlay rotation once with flips and non-square aspect, matching screenToImg", async () => {
  type Mat = [number, number, number, number, number, number];
  const mul = (m1: Mat, m2: Mat): Mat => [
    m1[0] * m2[0] + m1[2] * m2[1],
    m1[1] * m2[0] + m1[3] * m2[1],
    m1[0] * m2[2] + m1[2] * m2[3],
    m1[1] * m2[2] + m1[3] * m2[3],
    m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
    m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
  ];
  const applyPt = (m: Mat, x: number, y: number): [number, number] => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];

  const arcRecords = new Map<HTMLCanvasElement, { x: number; y: number; r: number; angle: number }[]>();
  const origGetContext = HTMLCanvasElement.prototype.getContext;
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (this: HTMLCanvasElement, kind: string) {
    if (kind !== "2d") return origGetContext.call(this, kind as never);
    let ctm: Mat = [1, 0, 0, 1, 0, 0];
    const stack: Mat[] = [];
    const target: Record<string, unknown> = {
      save: () => { stack.push([...ctm] as Mat); },
      restore: () => { const prev = stack.pop(); if (prev) ctm = prev; },
      setTransform: (a: number, b: number, c: number, d: number, e: number, f: number) => { ctm = [a, b, c, d, e, f]; },
      translate: (tx: number, ty: number) => { ctm = mul(ctm, [1, 0, 0, 1, tx, ty]); },
      scale: (sx: number, sy: number) => { ctm = mul(ctm, [sx, 0, 0, sy, 0, 0]); },
      rotate: (rad: number) => {
        const cos = Math.cos(rad);
        const sin = Math.sin(rad);
        ctm = mul(ctm, [cos, sin, -sin, cos, 0, 0]);
      },
      clearRect: () => { if (arcRecords.has(this)) arcRecords.set(this, []); },
      arc: (x: number, y: number, r: number) => {
        const [sx, sy] = applyPt(ctm, x, y);
        const angle = Math.atan2(ctm[1], ctm[0]);
        const list = arcRecords.get(this) ?? [];
        list.push({ x: sx, y: sy, r, angle });
        arcRecords.set(this, list);
      },
      measureText: (text: string) => ({ width: text.length * 6 }),
      getImageData: (...args: number[]) => new TestImageData(new Uint8ClampedArray(args[args.length - 2] * args[args.length - 1] * 4), args[args.length - 2], args[args.length - 1]),
      createImageData: (...args: number[]) => new TestImageData(new Uint8ClampedArray(args[args.length - 2] * args[args.length - 1] * 4), args[args.length - 2], args[args.length - 1]),
    };
    return new Proxy(target, {
      get: (obj, prop: string) => (prop in obj ? obj[prop] : () => undefined),
      set: (obj, prop: string, val: unknown) => { obj[prop] = val; return true; },
    }) as never;
  });

  const width = 16;
  const height = 32;
  const frames = Float32Array.from({ length: FRAMES * width * height }, (_, i) => Math.sin(i / 7));
  const model = new Model({
    width,
    height,
    panel_width_px: 160,
    _offline_float_stack: new DataView(frames.buffer),
    image_rotation: 1,
    flip_horizontal: true,
    flip_vertical: false,
    profile_line: [{ row: 4, col: 2 }, { row: 24, col: 12 }],
  });
  await mount(model);

  const imageCanvas = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3d-image"]')!;
  const overlayCanvas = imageCanvas.parentElement!.querySelectorAll("canvas")[2] as HTMLCanvasElement;
  expect([imageCanvas.width, imageCanvas.height]).toEqual([160, 80]);

  const arcs = arcRecords.get(overlayCanvas) ?? [];
  // Endpoint circles have radius 8 (halo 10); for 90 deg rotation + flip_horizontal,
  // screen positions are (20, 10) for (row=4, col=2) and (120, 60) for (row=24, col=12).
  const endpointCenters = arcs.filter((a) => Math.abs(a.r - 8) < 0.1);
  expect(endpointCenters).toHaveLength(2);
  expect(endpointCenters[0].x).toBeCloseTo(20, 1);
  expect(endpointCenters[0].y).toBeCloseTo(10, 1);
  expect(endpointCenters[1].x).toBeCloseTo(120, 1);
  expect(endpointCenters[1].y).toBeCloseTo(60, 1);
  // Under flip_horizontal + 90 deg rotation (applied once, not twice), det(M) < 0 and atan2(M[1], M[0]) = +90 deg.
  expect(Math.abs(endpointCenters[0].angle - Math.PI / 2)).toBeLessThan(1e-3);

  // Flip vertically too and verify overlay updates via flipRows dependency.
  act(() => model.set("flip_vertical", true));
  await settle();
  const flippedCenters = (arcRecords.get(overlayCanvas) ?? []).filter((a) => Math.abs(a.r - 8) < 0.1);
  expect(flippedCenters[0].x).toBeCloseTo(20, 1);
  expect(flippedCenters[0].y).toBeCloseTo(70, 1);
  expect(flippedCenters[1].x).toBeCloseTo(120, 1);
  expect(flippedCenters[1].y).toBeCloseTo(20, 1);

  // Drag endpoint 2 back with flip_vertical off: (100, 40) in canvas px -> (row=20, col=8).
  act(() => model.set("flip_vertical", false));
  await settle();
  const rect = { left: 0, top: 0, width: 160, height: 80, right: 160, bottom: 80 } as DOMRect;
  vi.spyOn(imageCanvas, "getBoundingClientRect").mockReturnValue(rect);
  vi.spyOn(imageCanvas.parentElement!, "getBoundingClientRect").mockReturnValue(rect);
  model.writes = [];
  const fireMouse = (type: string, clientX: number, clientY: number) => act(() => {
    imageCanvas.dispatchEvent(new MouseEvent(type, {
      bubbles: true, cancelable: true, clientX, clientY, button: 0, buttons: type === "mouseup" ? 0 : 1,
    }));
  });
  fireMouse("mousedown", 120, 60);
  fireMouse("mousemove", 100, 40);
  fireMouse("mouseup", 100, 40);
  await settle();
  const writes = model.written("profile_line");
  expect(writes).toHaveLength(1);
  expect((writes[0] as { row: number; col: number }[])[1]).toEqual({ row: 20, col: 8 });
});

it("detects columns for the clicked panel before snapping point 1 in multi-panel mode", async () => {
  const panelW = 48;
  const height = 48;
  const width = 96;
  const stack = new Float32Array(2 * height * width);
  for (let f = 0; f < 2; f++) {
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        // Panel 0 peak at (16, 16); Panel 1 peaks at (18, 20) [global col 68] and (30, 30) [global col 78]
        const d0 = (r - 16) ** 2 + (c - 16) ** 2;
        const d1 = (r - 18) ** 2 + (c - 68) ** 2;
        const d2 = (r - 30) ** 2 + (c - 78) ** 2;
        const d3 = (r - 18) ** 2 + (c - 78) ** 2;
        const d4 = (r - 30) ** 2 + (c - 68) ** 2;
        stack[f * height * width + r * width + c] =
          10 * Math.exp(-d0 / 4.5) +
          10 * Math.exp(-d1 / 4.5) +
          10 * Math.exp(-d2 / 4.5) +
          10 * Math.exp(-d3 / 4.5) +
          10 * Math.exp(-d4 / 4.5);
      }
    }
  }
  const model = new Model({
    width,
    height,
    n_panels: 2,
    num_panel_cols: panelW,
    columns: 2,
    n_slices: 2,
    _offline_float_stack: new DataView(stack.buffer),
    profile_line: [{ row: 24, col: 24 }, { row: 24, col: 36 }],
  });
  await mount(model);

  const snapBtn = el.querySelector<HTMLButtonElement>('button[aria-label="Column snap options"]')!;
  act(() => { snapBtn.click(); });
  await settle();
  const snapToggle = document.querySelector<HTMLInputElement>('input[aria-label="Toggle snap to atomic columns"]')!;
  act(() => { snapToggle.click(); });
  await settle();

  const canvas = el.querySelector<HTMLCanvasElement>('canvas[data-quantem-scientific-output="show3d-image"]')!;
  const rect = { left: 0, top: 0, width: canvas.width, height: canvas.height, right: canvas.width, bottom: canvas.height } as DOMRect;
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue(rect);
  vi.spyOn(canvas.parentElement!, "getBoundingClientRect").mockReturnValue(rect);

  // Click inside Panel 1 near (row=18.8, globalCol=68.9) where canvas maps linearly to [0..width, 0..height].
  const clickX = (68.9 / width) * canvas.width;
  const clickY = (18.8 / height) * canvas.height;
  model.writes = [];
  act(() => {
    canvas.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, cancelable: true, clientX: clickX, clientY: clickY, button: 0, buttons: 1 }));
    canvas.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, cancelable: true, clientX: clickX, clientY: clickY, button: 0, buttons: 0 }));
  });
  await settle();

  const writes = model.written("profile_line");
  expect(writes.length).toBeGreaterThanOrEqual(1);
  const firstPt = (writes[writes.length - 1] as { row: number; col: number }[])[0];
  expect(Math.hypot(firstPt.row - 18, firstPt.col - 68)).toBeLessThan(0.35);
});

it("emits no MUI Menu Fragment or uncontrolled Switch warnings", async () => {
  const errSpy = vi.spyOn(console, "error").mockImplementation(() => {});
  const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
  const model = new Model({
    profile_line: [{ row: 4, col: 2 }, { row: 4, col: 12 }],
  });
  await mount(model);
  const moreBtn = el.querySelector<HTMLButtonElement>('button[aria-label="More tools"]')!;
  act(() => { moreBtn.click(); });
  await settle();
  const kymoSwitch = el.querySelector<HTMLInputElement>('input[aria-label="Toggle kymograph space-time panel"]')!;
  act(() => { kymoSwitch.click(); });
  await settle();

  const messages = [...errSpy.mock.calls, ...warnSpy.mock.calls].flat().map(String);
  const bad = messages.filter((msg) => /Fragment|SwitchBase|uncontrolled/i.test(msg));
  expect(bad).toEqual([]);
});
