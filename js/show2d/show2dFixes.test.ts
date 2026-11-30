import { describe, expect, it } from "vitest";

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

    it("resamples 1024-bin raw histogram onto 256 clipped display bins and computes stats", () => {
      const bins = new Uint32Array(1024);
      bins[100] = 50;
      bins[200] = 150;
      bins[1020] = 5; // clipped out when displayMax < rawMax
      const res = resampleFftRangeAndHist({
        displayMin: 0,
        displayMax: 500,
        rawMin: 0,
        rawMax: 1024,
        bins,
      });
      expect(res.bins).toHaveLength(256);
      expect(Math.max(...res.bins)).toBeCloseTo(1, 6);
      expect(res.range).toEqual({ min: 0, max: 500 });
      expect(res.stats[1]).toBe(0);
      expect(res.stats[2]).toBe(500);
      expect(res.stats[0]).toBeGreaterThan(150);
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
});
