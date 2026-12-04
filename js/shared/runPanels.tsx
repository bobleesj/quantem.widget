/**
 * Shared layout, colormap engine, and power-spectrum helpers for ShowReconstruction and ShowSearch.
 */
import * as React from "react";
import { GPUColormapEngine } from "../display/colormaps";
import { createColormapEngine, createCPUColormapEngine, type DisplayColormapEngine } from "../display/cpuColormap";
import { onGPULost } from "../display/device";
import { applyHannWindow2D, fftshift, getDisplayFFT, zeroPadTopLeft, type DisplayFFT } from "../display/fft";
import { SPACING } from "../controlStyles";
import { InfoTooltip } from "./InfoTooltip";

export const RUN_PANEL_TEXT = 11;
export const RUN_PANEL_GAP = SPACING.XS;
export const PLATE: React.CSSProperties = { background: "rgba(0,0,0,0.6)", padding: "0 3px", borderRadius: 2, textShadow: "none" };
export const ON_IMAGE: React.CSSProperties = {
  position: "absolute",
  fontSize: RUN_PANEL_TEXT,
  color: "#fff",
  textShadow: "0 0 3px #000, 0 0 2px #000",
  pointerEvents: "none",
  lineHeight: "14px",
};

export function floatsOf(view: DataView | ArrayBuffer | null | undefined): Float32Array {
  if (!view || view.byteLength === 0) return new Float32Array(0);
  if (view instanceof ArrayBuffer) return new Float32Array(view.slice(0));
  return new Float32Array(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength));
}

export function useWidth(fallback: number): [React.RefCallback<HTMLDivElement>, number] {
  const [width, setWidth] = React.useState(fallback);
  const observer = React.useRef<ResizeObserver | null>(null);
  const ref = React.useCallback((element: HTMLDivElement | null) => {
    observer.current?.disconnect();
    observer.current = null;
    if (!element) return;
    observer.current = new ResizeObserver(([entry]) => {
      const next = Math.round(entry.contentRect.width);
      if (next > 0) setWidth(next);
    });
    observer.current.observe(element);
  }, []);
  return [ref, width];
}

export function useDisplayEngine(tag: string, smooth = false) {
  const [engine, setEngine] = React.useState<DisplayColormapEngine | null>(null);
  const slots = React.useRef(0);
  React.useEffect(() => {
    let disposed = false;
    let current: DisplayColormapEngine | null = null;
    createColormapEngine()
      .then((made) => {
        if (disposed) made.destroy();
        else {
          current = made;
          setEngine(made);
        }
      })
      .catch((error) => console.error(`[${tag}] colormap engine failed to start`, error));
    const stop = onGPULost(() => {
      if (disposed || !(current instanceof GPUColormapEngine)) return;
      const lost = current;
      current = createCPUColormapEngine();
      setEngine(current);
      lost.destroy();
    });
    return () => {
      disposed = true;
      stop();
      current?.destroy();
    };
  }, [tag]);
  return React.useMemo(() => ({ engine, slot: () => slots.current++, smooth }), [engine, smooth]);
}

export function Panel({
  title,
  hint,
  info,
  children,
  colors,
  theme,
  area,
  style,
}: {
  title: string;
  hint?: React.ReactNode;
  info?: React.ReactNode;
  children: React.ReactNode;
  colors: { bgAlt: string; textMuted: string };
  theme: "light" | "dark";
  area?: string;
  style?: React.CSSProperties;
}) {
  return (
    <div style={{ gridArea: area, borderRadius: 4, padding: `${RUN_PANEL_GAP}px 6px 6px`, minWidth: 0, background: colors.bgAlt, display: "flex", flexDirection: "column", ...style }}>
      <div style={{ fontSize: 12, lineHeight: "18px", marginBottom: 2, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
        <b>{title}</b>
        {hint && <span style={{ color: colors.textMuted, fontSize: RUN_PANEL_TEXT }}> · {hint}</span>}
        {info && <InfoTooltip text={info} theme={theme} toggleOnClick />}
      </div>
      {children}
    </div>
  );
}

export type Spectrum = {
  image: Float32Array;
  size: number;
  low: number;
  high: number;
  ringPx: number;
  edgeQ: number;
  spotPm: number | null;
  spotPx: number;
};

function finestSpot(image: Float32Array, size: number, dq: number): { pm: number | null; px: number } {
  const half = size / 2;
  const rings: number[][] = Array.from({ length: Math.floor(half) }, () => []);
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const radius = Math.round(Math.hypot(r - half, c - half));
      if (radius < rings.length) rings[radius].push(image[r * size + c]);
    }
  }
  const contrast = rings.map((ring) => {
    if (ring.length < 8) return 0;
    const sorted = Float32Array.from(ring).sort();
    return sorted[sorted.length - 1] - sorted[sorted.length >> 1];
  });
  const outer = contrast.slice(Math.floor(0.8 * contrast.length)).sort((a, b) => a - b);
  const needed = Math.max(2, (outer.length ? outer[outer.length >> 1] : 0) + 0.7);
  for (let radius = Math.floor(0.8 * contrast.length) - 1; radius * dq >= 0.25; radius--) {
    if (contrast[radius] >= needed) return { pm: 100 / (radius * dq), px: radius };
  }
  return { pm: null, px: 0 };
}

export function usePowerSpectrum(
  data: Float32Array | null | undefined,
  rows: number,
  cols: number,
  pixelA: number,
  options: {
    region?: { row: number; col: number; size: number } | null;
    deferRaf?: boolean;
    computeSpot?: boolean;
    tag?: string;
  } = {},
): Spectrum | null {
  const { region = null, deferRaf = false, computeSpot = false, tag = "Spectrum" } = options;
  const [spectrum, setSpectrum] = React.useState<Spectrum | null>(null);
  const fft = React.useRef<DisplayFFT | null>(null);
  const generation = React.useRef(0);
  React.useEffect(() => {
    if (!data || !rows || !cols || data.length < rows * cols) {
      setSpectrum(null);
      return;
    }
    const mine = ++generation.current;
    (async () => {
      if (deferRaf) {
        await new Promise((resolve) => requestAnimationFrame(resolve));
        if (mine !== generation.current) return;
      }
      const engine = fft.current || (fft.current = await getDisplayFFT());
      const r0 = region ? region.row : 0;
      const c0 = region ? region.col : 0;
      const h = region ? region.size : rows;
      const w = region ? region.size : cols;
      const crop = new Float32Array(h * w);
      let mean = 0;
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          const value = data[(r0 + r) * cols + c0 + c];
          crop[r * w + c] = value;
          mean += value;
        }
      }
      mean /= h * w;
      for (let index = 0; index < crop.length; index++) crop[index] -= mean;
      applyHannWindow2D(crop, w, h);
      let n = 256;
      while (n < Math.max(h, w)) n <<= 1;
      const out = await engine.fft2D(zeroPadTopLeft(crop, w, h, n, n), new Float32Array(n * n), n, n, false);
      if (mine !== generation.current) return;
      fftshift(out.real, n, n);
      fftshift(out.imag, n, n);
      const dq = 1 / (n * pixelA);
      const half = Math.max(4, Math.min(n / 2, Math.round(2.6 / dq)));
      const size = 2 * half;
      const image = new Float32Array(size * size);
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) {
          const index = (n / 2 - half + r) * n + (n / 2 - half + c);
          image[r * size + c] = Math.log10(out.real[index] ** 2 + out.imag[index] ** 2 + 1e-12);
        }
      }
      const sorted = Float32Array.from(image).sort();
      const spot = computeSpot ? finestSpot(image, size, dq) : { pm: null, px: 0 };
      setSpectrum({
        image,
        size,
        low: sorted[Math.floor(0.5 * sorted.length)],
        high: sorted[Math.floor(0.9995 * (sorted.length - 1))],
        ringPx: 2 / dq <= half ? 2 / dq : 0,
        edgeQ: half * dq,
        spotPm: spot.pm,
        spotPx: spot.px,
      });
    })().catch((error) => console.error(`[${tag}] spectrum failed`, error));
  }, [data, rows, cols, region, pixelA, deferRaf, computeSpot, tag]);
  return spectrum;
}
