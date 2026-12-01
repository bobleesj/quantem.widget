import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { resolvePanelDenoiseKnobs } from "../display/filter";
import { fftClickReadout } from "../display/fft";
import { createRafDragCoalescer } from "./dragCoalescer";
import { resolveToggleDenoiseUpdate, scopedKnobValues } from "./denoiseHelpers";
import {
  computeSubpixelFftClickReadout,
  fftScreenToImageCoords,
  resampleFftRangeAndHist,
  scaleCanvasPointerDelta,
} from "./fftReadout";
import { resolveGalleryGridLayout } from "./galleryLayout";
import {
  ensureFloat32Frame,
  imagePointToScreen,
  rotateDeltaToPanelSpace,
  screenPointToImage,
} from "./panelView";

class TestImageData {
  constructor(readonly data: Uint8ClampedArray, readonly width: number, readonly height: number) {}
}

type CapturedPaint = { slot: number; pixels: Uint8ClampedArray; width: number; height: number; pass: "batched" | "scaled" };
const capturedPaints = vi.hoisted(() => [] as CapturedPaint[]);
const capturedEngineCalls = vi.hoisted(() => [] as string[]);

vi.mock("../display/cpuColormap", async (importOriginal) => {
  const original = await importOriginal<typeof import("../display/cpuColormap")>();
  return {
    ...original,
    createColormapEngine: async () => {
      const engine = await original.createColormapEngine();
      for (const name of ["uploadData", "uploadUint8Data", "computeRangeBatch", "computeHistogramWithRange"] as const) {
        const origFn = (engine[name] as (...args: unknown[]) => unknown).bind(engine);
        (engine as unknown as Record<string, unknown>)[name] = (...args: unknown[]) => {
          capturedEngineCalls.push(`${name}:${args[0]}`);
          return origFn(...args);
        };
      }
      const origBatched = engine.renderSlotsToImageBitmapAsync.bind(engine);
      engine.renderSlotsToImageBitmapAsync = async (indices, ...rest) => {
        const bitmaps = await origBatched(indices, ...rest);
        bitmaps?.forEach((bitmap, idx) => {
          if (!bitmap) return;
          const img = bitmap as unknown as TestImageData;
          capturedPaints.push({ slot: indices[idx], pixels: img.data, width: img.width, height: img.height, pass: "batched" });
        });
        return bitmaps;
      };
      const origScaled = engine.renderSlotScaledToImageBitmapAsync.bind(engine);
      engine.renderSlotScaledToImageBitmapAsync = async (slot, ...rest) => {
        const bitmap = await origScaled(slot, ...rest);
        if (bitmap) {
          const img = bitmap as unknown as TestImageData;
          capturedPaints.push({ slot, pixels: img.data, width: img.width, height: img.height, pass: "scaled" });
        }
        return bitmap;
      };
      return engine;
    },
  };
});

const { default: { render: renderShow2D }, SHOW2D_STANDALONE_VIEW_STATE_KEYS } = await import("./index");

describe("Show2D P0/P1 helpers", () => {
  describe("Denoise toggle ON & knob scoping", () => {
    it("sets both scalar displayFilter and per-panel denoise_modes to gaussian when toggling ON with empty config", () => {
      const update = resolveToggleDenoiseUpdate({
        nextEnabled: true,
        nImages: 2,
        selectedIdx: 0,
        denoiseScopeAll: true,
        denoiseBaseMode: "none",
        displayFilters: ["none", "none"],
        spatialBins: [1, 1],
      });
      expect(update.displayFilter).toBe("gaussian");
      expect(update.displayFilters).toEqual(["gaussian", "gaussian"]);

      const resolved0 = resolvePanelDenoiseKnobs(
        0,
        update.displayFilters,
        undefined,
        undefined,
        { mode: update.displayFilter!, sigma: 4, bin: 1 },
      );
      expect(resolved0.mode).toBe("gaussian");
    });

    it("syncs denoise_modes when scalar denoiseBaseMode was set while denoise_modes stayed none", () => {
      const update = resolveToggleDenoiseUpdate({
        nextEnabled: true,
        nImages: 3,
        selectedIdx: 1,
        denoiseScopeAll: false,
        denoiseBaseMode: "anscombe",
        displayFilters: ["none", "none", "none"],
        spatialBins: [1, 1, 1],
      });
      expect(update.displayFilter).toBeUndefined();
      expect(update.displayFilters).toEqual(["none", "anscombe", "none"]);
      const resolved1 = resolvePanelDenoiseKnobs(
        1,
        update.displayFilters,
        undefined,
        undefined,
        { mode: "anscombe", sigma: 4, bin: 1 },
      );
      expect(resolved1.mode).toBe("anscombe");
    });

    it("returns empty updates when toggling OFF (config preserved)", () => {
      expect(resolveToggleDenoiseUpdate({
        nextEnabled: false,
        nImages: 2,
        selectedIdx: 0,
        denoiseScopeAll: true,
        denoiseBaseMode: "gaussian",
        displayFilters: ["gaussian", "gaussian"],
        spatialBins: [1, 1],
      })).toEqual({});
    });

    it("scopes knob edits safely per panel or across all panels", () => {
      expect(scopedKnobValues(["none"], "gaussian", "none", 3, 1, false)).toEqual(["none", "gaussian", "none"]);
      expect(scopedKnobValues(["none", "none"], "anscombe", "none", 2, 0, true)).toEqual(["anscombe", "anscombe"]);
    });
  });

  describe("FFT CSS scaling, sub-pixel centroid precision, and histogram resampling", () => {
    it("scales pointer coordinates and pan deltas by canvas backing ratio", () => {
      // Backing canvas is 450x450, CSS box is shrunk to 225x225 (2x CSS scale)
      const pt = fftScreenToImageCoords({
        clientX: 112.5 + 10,
        clientY: 112.5 + 10,
        rect: { left: 10, top: 10, width: 225, height: 225 },
        canvasWidth: 450,
        canvasHeight: 450,
        fftWidth: 128,
        fftHeight: 128,
        fftZoom: 2,
        fftPanX: 0,
        fftPanY: 0,
      });
      expect(pt).not.toBeNull();
      expect(pt!.col).toBeCloseTo(64, 5);
      expect(pt!.row).toBeCloseTo(64, 5);

      // Quarter-canvas offset (CSS 56.25px -> backing 112.5px -> shifted by +32 fft px at zoom 1)
      const ptZ1 = fftScreenToImageCoords({
        clientX: 10 + 56.25,
        clientY: 10 + 168.75,
        rect: { left: 10, top: 10, width: 225, height: 225 },
        canvasWidth: 450,
        canvasHeight: 450,
        fftWidth: 128,
        fftHeight: 128,
        fftZoom: 1,
        fftPanX: 0,
        fftPanY: 0,
      });
      expect(ptZ1).not.toBeNull();
      expect(ptZ1!.col).toBeCloseTo(32, 5);
      expect(ptZ1!.row).toBeCloseTo(96, 5);

      const delta = scaleCanvasPointerDelta(15, -20, { width: 225, height: 225 }, 450, 450);
      expect(delta).toEqual({ dx: 30, dy: -40 });
    });

    it("preserves sub-pixel 3x3 centroid precision instead of rounding row/col", () => {
      const row = 30.35;
      const col = 40.72;
      const subpixel = computeSubpixelFftClickReadout(row, col, 64, 64, 0.2)!;
      const rounded = fftClickReadout(Math.round(row), Math.round(col), 64, 64, 0.2)!;

      // Exact Euclidean shifted offset (-1.65, +8.72) on 64x64 with pixelSize=0.2
      const expectedQ = Math.hypot((row - 32) / (64 * 0.2), (col - 32) / (64 * 0.2));
      expect(subpixel.spatialFreq).toBeCloseTo(expectedQ, 8);
      expect(subpixel.dSpacing).toBeCloseTo(1 / expectedQ, 8);
      expect(Math.abs(subpixel.dSpacing! - rounded.dSpacing!)).toBeGreaterThan(1e-3);
      expect(computeSubpixelFftClickReadout(32.2, 32.1, 64, 64, 0.2)).toBeNull();
    });

    it("maps 256-bin [displayMin, displayMax] histogram directly even when displayMax < rawMax", () => {
      const bins = new Uint32Array(256);
      bins[100] = 50;
      bins[200] = 150;
      const res = resampleFftRangeAndHist({
        displayMin: 0,
        displayMax: 500,
        rawMin: 0,
        rawMax: 1e6,
        bins,
      });
      expect(res.bins).toHaveLength(256);
      expect(res.bins[200]).toBeCloseTo(1, 6);
      expect(res.bins[100]).toBeCloseTo(50 / 150, 6);
      expect(res.range).toEqual({ min: 0, max: 500 });
      expect(res.stats[1]).toBe(0);
      expect(res.stats[2]).toBe(500);
      expect(res.stats[0]).toBeLessThan(500);
      expect(res.stats[0]).toBeGreaterThan(250);
      expect(res.stats[3]).toBeGreaterThan(0);
    });
  });

  describe("rAF drag coalescing for profile_line and roi_list", () => {
    it("coalesces multiple rapid pointer moves per frame and commits trait once on release", () => {
      const callbacks: Array<() => void> = [];
      let nextId = 1;
      const previews: number[] = [];
      const commits: number[] = [];

      const coalescer = createRafDragCoalescer<number>(
        (value) => previews.push(value),
        (cb) => {
          callbacks.push(cb);
          return nextId++;
        },
        () => {},
      );

      coalescer.push(10);
      coalescer.push(20);
      coalescer.push(30);
      expect(callbacks).toHaveLength(1);
      expect(previews).toEqual([]);
      expect(commits).toEqual([]);

      // Fire the single scheduled frame: only latest move (30) is previewed
      callbacks.shift()!();
      expect(previews).toEqual([30]);
      expect(commits).toEqual([]);

      // Push two more moves without an animation frame before mouseup
      coalescer.push(40);
      coalescer.push(55);
      expect(commits).toEqual([]);

      // On mouseup, flushAndCommit commits once with final value (55)
      coalescer.flushAndCommit((val) => commits.push(val));
      expect(previews).toEqual([30, 55]);
      expect(commits).toEqual([55]);
      expect(coalescer.hasPending()).toBe(false);
    });
  });

  describe("Gallery Columns=4 layout at 1440px", () => {
    it("keeps 4 columns on 1 row at 1440px when panel+gap fits", () => {
      // Viewport 1440px minus root p:2 padding (32px) => 1408px content width; 4x340px + 3x8px = 1384px
      const fitsStrict = resolveGalleryGridLayout({
        isGallery: true,
        effectiveNcols: 4,
        canvasW: 340,
        panelGapPx: 8,
        galleryOuterBorderPx: 0,
        containerWidth: 1408,
      });
      expect(fitsStrict.galleryGridWidth).toBe(1384);
      expect(fitsStrict.galleryGridColumns).toBe("repeat(4, minmax(0, 340px))");

      // 4x350px + 3x4px = 1412px fits 1440px panel+gap rule even inside p:2 (1408px)
      const fitsTolerance = resolveGalleryGridLayout({
        isGallery: true,
        effectiveNcols: 4,
        canvasW: 350,
        panelGapPx: 4,
        galleryOuterBorderPx: 0,
        containerWidth: 1408,
      });
      expect(fitsTolerance.galleryGridColumns).toBe("repeat(4, minmax(0, 350px))");
    });

    it("falls back to auto-fit wrapping when container cannot fit panel+gap", () => {
      const tooWide = resolveGalleryGridLayout({
        isGallery: true,
        effectiveNcols: 4,
        canvasW: 450,
        panelGapPx: 4,
        galleryOuterBorderPx: 0,
        containerWidth: 1408,
      });
      expect(tooWide.galleryGridColumns).toBe("repeat(auto-fit, minmax(min(100%, 450px), 450px))");

      const narrowPhone = resolveGalleryGridLayout({
        isGallery: true,
        effectiveNcols: 4,
        canvasW: 300,
        panelGapPx: 4,
        galleryOuterBorderPx: 0,
        containerWidth: 374,
      });
      expect(narrowPhone.galleryGridColumns).toBe("repeat(auto-fit, minmax(min(100%, 300px), 300px))");
    });
  });

  describe("value_flip, uint8 preview, orientation transforms, and mouseleave commits", () => {
    class MockWidgetModel {
      values: Record<string, unknown>;
      listeners = new Map<string, Set<() => void>>();
      save_changes = vi.fn();
      send = vi.fn();
      constructor(initial: Record<string, unknown>) {
        this.values = { ...initial };
      }
      get(key: string) {
        return this.values[key];
      }
      set(key: string, value: unknown) {
        this.values[key] = value;
        this.listeners.get(`change:${key}`)?.forEach((fn) => fn());
      }
      on(key: string, fn: () => void) {
        if (!this.listeners.has(key)) this.listeners.set(key, new Set());
        this.listeners.get(key)!.add(fn);
      }
      off(key: string, fn: () => void) {
        this.listeners.get(key)?.delete(fn);
      }
    }

    let frames: Map<number, FrameRequestCallback>;
    let nextFrame: number;
    let hostEl: HTMLDivElement;
    let cleanup: (() => void) | undefined;
    let drawnTexts: string[];

    async function settle() {
      await act(async () => {
        for (let i = 0; i < 30; i++) await Promise.resolve();
      });
    }

    async function paintFrame() {
      const pending = [...frames.values()];
      frames.clear();
      for (const cb of pending) {
        act(() => cb(0));
        await settle();
      }
    }

    async function flushAllFrames(limit = 8) {
      for (let i = 0; i < limit && frames.size > 0; i++) {
        await paintFrame();
      }
    }

    function createFloatView(...arrays: Float32Array[]): DataView {
      const total = arrays.reduce((acc, arr) => acc + arr.length, 0);
      const out = new Float32Array(total);
      let offset = 0;
      for (const arr of arrays) {
        out.set(arr, offset);
        offset += arr.length;
      }
      return new DataView(out.buffer);
    }

    function baseModelValues(overrides: Record<string, unknown> = {}): Record<string, unknown> {
      const w = Number(overrides.width ?? 16);
      const h = Number(overrides.height ?? 16);
      const frameA = Float32Array.from({ length: w * h }, (_, idx) => 10 + (80 * idx) / Math.max(1, w * h - 1));
      return {
        n_images: 1,
        width: w,
        height: h,
        frame_bytes: createFloatView(frameA),
        cmap: "gray",
        labels: ["Frame A"],
        is_rgb: [false],
        columns: 2,
        show_fft: false,
        show_controls: true,
        show_stats: true,
        show_colorbar: true,
        link_contrast: true,
        link_zoom: true,
        link_pan: true,
        panel_cmaps: [],
        hidden_panels: [],
        panel_order: [],
        log_scale: false,
        value_flip: false,
        auto_contrast: false,
        image_rotations: [0],
        image_flips_horizontal: [false],
        image_flips_vertical: [false],
        panel_frame_counts: [1],
        panel_frame_indices: [0],
        panel_stack_offsets: [-1],
        selected_idx: 0,
        stats_mean: [50],
        stats_min: [10],
        stats_max: [90],
        stats_std: [20],
        fft_window: true,
        fft_metrics: false,
        pixel_size: 0,
        pixel_unit: "pixels",
        show_scale_bar: false,
        show_panel_titles: true,
        title: "",
        n_pages: 1,
        page_idx: 0,
        ...overrides,
      };
    }

    beforeEach(() => {
      capturedPaints.length = 0;
      capturedEngineCalls.length = 0;
      drawnTexts = [];
      frames = new Map();
      nextFrame = 0;
      vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
      vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
      vi.stubGlobal("ImageData", TestImageData);
      vi.stubGlobal("createImageBitmap", (img: TestImageData) =>
        Promise.resolve(Object.assign(new TestImageData(Uint8ClampedArray.from(img.data), img.width, img.height), { close() {} })),
      );
      vi.stubGlobal("requestAnimationFrame", (fn: FrameRequestCallback) => {
        frames.set(++nextFrame, fn);
        return nextFrame;
      });
      vi.stubGlobal("cancelAnimationFrame", (id: number) => {
        frames.delete(id);
      });
      vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function () {
        return new Proxy(
          {},
          {
            get: (target: Record<string, unknown>, prop: string) =>
              prop in target
                ? target[prop]
                : prop === "fillText"
                  ? (text: string) => { drawnTexts.push(String(text)); }
                  : prop === "measureText"
                    ? (text: string) => ({ width: text.length * 6 })
                    : prop === "getImageData"
                      ? (_x: number, _y: number, w: number, h: number) => new TestImageData(new Uint8ClampedArray(w * h * 4), w, h)
                      : prop === "createImageData"
                        ? (w: number, h: number) => new TestImageData(new Uint8ClampedArray(w * h * 4), w, h)
                        : () => undefined,
            set: (target: Record<string, unknown>, prop: string, value: unknown) => {
              target[prop] = value;
              return true;
            },
          },
        ) as never;
      });
      hostEl = document.createElement("div");
      document.body.append(hostEl);
    });

    afterEach(async () => {
      act(() => cleanup?.());
      cleanup = undefined;
      await settle();
      hostEl.remove();
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    });

    it("includes value_flip in SHOW2D_STANDALONE_VIEW_STATE_KEYS", () => {
      expect(SHOW2D_STANDALONE_VIEW_STATE_KEYS).toContain("value_flip");
    });

    it("toggles value_flip in the DOM and updates pixels, stats, colorbar limits, and histogram without server changes", async () => {
      const model = new MockWidgetModel(baseModelValues());
      act(() => {
        cleanup = renderShow2D({ model, el: hostEl } as never) as (() => void) | undefined;
      });
      await settle();
      await flushAllFrames();

      const colorbarToggle = hostEl.querySelector<HTMLInputElement>('input[aria-label="Show colorbar"]');
      expect(colorbarToggle).not.toBeNull();
      act(() => {
        colorbarToggle!.click();
      });
      await settle();
      await flushAllFrames();

      const beforePaint = capturedPaints.filter((p) => p.slot === 0).slice(-1)[0];
      expect(beforePaint).toBeDefined();
      expect(beforePaint.pixels[0]).toBeLessThan(beforePaint.pixels[(16 * 16 - 1) * 4]);
      expect(hostEl.textContent).toContain("Mean 50");
      expect(hostEl.textContent).toContain("Min 10");
      expect(hostEl.textContent).toContain("Max 90");
      expect(drawnTexts.some((t) => t.startsWith("10"))).toBe(true);
      expect(drawnTexts.some((t) => t.startsWith("90"))).toBe(true);

      drawnTexts.length = 0;
      const flipToggle = hostEl.querySelector<HTMLInputElement>('input[aria-label="Flip sign"]');
      expect(flipToggle).not.toBeNull();
      act(() => {
        flipToggle!.click();
      });
      await settle();
      await flushAllFrames();

      expect(model.get("value_flip")).toBe(true);
      const afterPaint = capturedPaints.filter((p) => p.slot === 0).slice(-1)[0];
      expect(afterPaint.pixels[0]).toBeGreaterThan(afterPaint.pixels[(16 * 16 - 1) * 4]);
      expect(hostEl.textContent).toContain("Mean -50");
      expect(hostEl.textContent).toContain("Min -90");
      expect(hostEl.textContent).toContain("Max -10");
      expect(hostEl.textContent).toContain("Std 20");
      expect(drawnTexts.some((t) => t.startsWith("-90"))).toBe(true);
      expect(drawnTexts.some((t) => t.startsWith("-10"))).toBe(true);
    });

    it("keeps RGB panel stats un-flipped while negating grayscale panel stats when value_flip is on", async () => {
      const w = 8, h = 8;
      const rgbPixels = Float32Array.from({ length: w * h * 3 }, () => 0.4);
      const grayPixels = Float32Array.from({ length: w * h }, () => 25);
      const model = new MockWidgetModel(baseModelValues({
        n_images: 2,
        width: w,
        height: h,
        frame_bytes: createFloatView(rgbPixels, grayPixels),
        is_rgb: [true, false],
        labels: ["Color panel", "Gray panel"],
        image_rotations: [0, 0],
        image_flips_horizontal: [false, false],
        image_flips_vertical: [false, false],
        panel_frame_counts: [1, 1],
        panel_frame_indices: [0, 0],
        panel_stack_offsets: [-1, -1],
        selected_idx: 0,
        value_flip: true,
        stats_mean: [0.4, 25],
        stats_min: [0.2, 20],
        stats_max: [0.6, 30],
        stats_std: [0.1, 5],
      }));
      act(() => {
        cleanup = renderShow2D({ model, el: hostEl } as never) as (() => void) | undefined;
      });
      await settle();
      await flushAllFrames();

      // RGB panel (idx 0) should NOT negate
      expect(hostEl.textContent).toContain("Min 0.20");
      expect(hostEl.textContent).toContain("Max 0.60");

      act(() => {
        model.set("selected_idx", 1);
      });
      await settle();
      await flushAllFrames();

      // Grayscale panel (idx 1) negates cleanly
      expect(hostEl.textContent).toContain("Mean -25");
      expect(hostEl.textContent).toContain("Min -30");
      expect(hostEl.textContent).toContain("Max -20");
    });

    it("commits coalesced profile and ROI drags on mouseleave even when rAF already flushed", async () => {
      // Unit proof: after rAF fires, hasPending() is false, yet flushAndCommit commits latest moved value
      const callbacks: Array<() => void> = [];
      let committed: number | null = null;
      const coalescer = createRafDragCoalescer<number>(
        () => {},
        (cb) => { callbacks.push(cb); return callbacks.length; },
        () => {},
      );
      coalescer.push(42);
      callbacks.shift()!();
      expect(coalescer.hasPending()).toBe(false);
      coalescer.flushAndCommit((val) => { committed = val; });
      expect(committed).toBe(42);

      // DOM proof for profile drag mouseleave
      const model = new MockWidgetModel(baseModelValues({
        width: 100,
        height: 100,
        panel_width_px: 400,
        show_controls: false,
        profile_active: true,
        profile_line: [{ row: 10, col: 10 }, { row: 80, col: 80 }],
      }));
      act(() => {
        cleanup = renderShow2D({ model, el: hostEl } as never) as (() => void) | undefined;
      });
      await settle();
      await flushAllFrames();

      const canvas = hostEl.querySelector<HTMLCanvasElement>('[data-show2d-main-canvas="0"]');
      expect(canvas).not.toBeNull();
      const panelBox = canvas!.parentElement!;
      vi.spyOn(canvas!, "getBoundingClientRect").mockReturnValue({
        left: 0, top: 0, width: canvas!.width, height: canvas!.height, right: canvas!.width, bottom: canvas!.height, x: 0, y: 0, toJSON: () => ({}),
      });
      const scale = canvas!.width / 100;
      act(() => {
        panelBox.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, clientX: 10 * scale, clientY: 10 * scale, button: 0 }));
      });
      await settle();
      act(() => {
        panelBox.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, clientX: 30 * scale, clientY: 50 * scale }));
      });
      await flushAllFrames();
      expect(frames.size).toBe(0);
      act(() => {
        // React 18 synthesizes onMouseLeave from bubbling mouseout leaving the element boundary
        panelBox.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body }));
      });
      await settle();

      const updatedProfile = model.get("profile_line") as Array<{ row: number; col: number }>;
      expect(updatedProfile[0].col).toBeCloseTo(30, 0);
      expect(updatedProfile[0].row).toBeCloseTo(50, 0);

      // DOM proof for ROI drag mouseleave
      act(() => cleanup?.());
      cleanup = undefined;
      await settle();

      const roiModel = new MockWidgetModel(baseModelValues({
        width: 100,
        height: 100,
        panel_width_px: 400,
        show_controls: false,
        roi_active: true,
        roi_list: [{ row: 40, col: 40, radius: 10, radius_inner: 4, width: 20, height: 20, shape: "circle" }],
        roi_selected_idx: 0,
      }));
      act(() => {
        cleanup = renderShow2D({ model: roiModel, el: hostEl } as never) as (() => void) | undefined;
      });
      await settle();
      await flushAllFrames();

      const roiCanvas = hostEl.querySelector<HTMLCanvasElement>('[data-show2d-main-canvas="0"]');
      expect(roiCanvas).not.toBeNull();
      const roiBox = roiCanvas!.parentElement!;
      vi.spyOn(roiCanvas!, "getBoundingClientRect").mockReturnValue({
        left: 0, top: 0, width: roiCanvas!.width, height: roiCanvas!.height, right: roiCanvas!.width, bottom: roiCanvas!.height, x: 0, y: 0, toJSON: () => ({}),
      });
      const roiScale = roiCanvas!.width / 100;
      act(() => {
        roiBox.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, clientX: 40 * roiScale, clientY: 40 * roiScale, button: 0 }));
      });
      await settle();
      act(() => {
        roiBox.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, clientX: 60 * roiScale, clientY: 70 * roiScale }));
      });
      await flushAllFrames();
      expect(frames.size).toBe(0);
      act(() => {
        roiBox.dispatchEvent(new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body }));
      });
      await settle();

      const updatedRoi = roiModel.get("roi_list") as Array<{ row: number; col: number }>;
      expect(updatedRoi[0].col).toBe(60);
      expect(updatedRoi[0].row).toBe(70);
    });

    it("converts uint8 frames cleanly before filtering/uploading and supports profile sparkline in uint8 preview mode", async () => {
      const converted = ensureFloat32Frame(new Uint8Array([0, 128, 255]));
      expect(converted).toBeInstanceOf(Float32Array);
      expect(Array.from(converted)).toEqual([0, 128, 255]);
      const passthrough = new Float32Array([1.5, -2.5]);
      expect(ensureFloat32Frame(passthrough)).toBe(passthrough);

      const w = 16, h = 16;
      const bytePixels = Uint8Array.from({ length: w * h }, (_, idx) => Math.min(255, idx));
      const model = new MockWidgetModel(baseModelValues({
        width: w,
        height: h,
        offline: true,
        _offline_mins: [0],
        _offline_maxs: [255],
        frame_bytes: new DataView(bytePixels.buffer),
        profile_active: true,
        profile_line: [{ row: 2, col: 2 }, { row: 12, col: 14 }],
      }));
      act(() => {
        cleanup = renderShow2D({ model, el: hostEl } as never) as (() => void) | undefined;
      });
      await settle();
      await flushAllFrames();

      expect(capturedEngineCalls).toContain("uploadUint8Data:0");
      const sparkline = hostEl.querySelector<HTMLCanvasElement>('canvas[aria-label="Line intensity profile"]');
      expect(sparkline).not.toBeNull();

      capturedEngineCalls.length = 0;
      act(() => {
        model.set("denoise", "gaussian");
        model.set("denoise_sigma", 1.5);
        model.set("denoise_enabled", true);
      });
      await settle();
      await flushAllFrames();

      expect(capturedEngineCalls).toContain("uploadData:0");
    });

    it("preserves aspect ratio on odd 90-degree standalone rotations and round-trips flipped/rotated coordinates", async () => {
      const width = 200;
      const height = 100;
      for (const rotationTurns of [0, 1, 2, 3]) {
        for (const flipX of [false, true]) {
          for (const flipY of [false, true]) {
            const odd = rotationTurns % 2 !== 0;
            const placement = {
              canvasW: odd ? 200 : 400,
              canvasH: odd ? 400 : 200,
              zoom: 2.25,
              panX: 18,
              panY: -12,
              rotationTurns,
              flipX,
              flipY,
            };
            const screenPt = imagePointToScreen(35, 140, width, height, placement);
            const roundTrip = screenPointToImage(screenPt.x, screenPt.y, width, height, placement);
            expect(roundTrip.imgRow).toBeCloseTo(35, 6);
            expect(roundTrip.imgCol).toBeCloseTo(140, 6);
          }
        }
      }
      const rotatedDelta = rotateDeltaToPanelSpace(15, -7, 1);
      expect(rotatedDelta).toEqual({ x: 7, y: 15 });

      const rectFrame = Float32Array.from({ length: 32 * 16 }, (_, idx) => idx);
      const model = new MockWidgetModel(baseModelValues({
        width: 32,
        height: 16,
        frame_bytes: createFloatView(rectFrame),
        _export_light: true,
        image_rotations: [1],
        panel_width_px: 200,
        show_controls: false,
      }));
      act(() => {
        cleanup = renderShow2D({ model, el: hostEl } as never) as (() => void) | undefined;
      });
      await settle();
      await flushAllFrames();

      const canvas = hostEl.querySelector<HTMLCanvasElement>('[data-show2d-main-canvas="0"]');
      expect(canvas).not.toBeNull();
      expect(canvas!.width).toBe(200);
      expect(canvas!.height).toBe(400);
    });
  });
});
