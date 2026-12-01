import { WIDGET_UI_FONT as SHOW4DSTEM_UI_FONT } from "../theme";

// A .qem viewer URL ends in the exported file name, which also names a granted local file.
export const qemFileName = (url: string): string => url.slice(url.lastIndexOf("/") + 1);

// The exported page reduces the 4D counts on WebGPU (no JavaScript reducer);
// without an adapter the saved views stay visible and the page says why.
export const OFFLINE_NEEDS_WEBGPU =
  "Needs WebGPU: this page computes virtual images and diffraction patterns from the 4D data on WebGPU, " +
  "which this browser does not provide. The images shown were saved at export and do not follow the detector. " +
  "Open the page in a browser with WebGPU (Chrome, Edge or Safari 26) to explore.";

export function viSourceLabel(source: string): string {
  if (source === "roi") return "ROI";
  if (source === "DPC_row") return "DPC row";
  if (source === "DPC_col") return "DPC col";
  if (source === "COM_row") return "CoM_r";
  if (source === "COM_col") return "CoM_c";
  if (source === "iDPC") return "iDPC";
  if (source === "Direct") return "Direct ptycho";
  return source;
}

export const VI_GPU_SLOT = 41;
export const COMPARE_GPU_SLOT_BASE = 60; // per-panel compare slots: 60, 61, 62, ...
export type DpcGpuSource = "DPC_row" | "DPC_col" | "iDPC";
export type ViGpuSource = "roi" | DpcGpuSource;
export type ViGpuRangeMode = "cpu" | "gpu";
/** The per-image values of the virtual-image stats bar and histogram. */
export type ViDisplayValues = {
  stats: number[];
  dataMin: number;
  dataMax: number;
  histogramData: Float32Array | null;
  histogramBins: Float32Array | null;
};
export type ViGpuImage = {
  source: ViGpuSource;
  slot: number;
  width: number;
  height: number;
  rangeMode: ViGpuRangeMode;
  rawVersionAfter: number;
};

// DPC products are signed center-of-mass shifts: they share the WebGPU DPC
// path and display on a range symmetric about zero.
export function isDpcGpuSource(source: string): source is DpcGpuSource {
  return source === "DPC_row" || source === "DPC_col" || source === "iDPC";
}

export const HOVER_PRESETS = ["bf", "abf", "adf"] as const;
export type HoverPreset = typeof HOVER_PRESETS[number];
export type HoverPrefix = { source: string; scan: string; start: number; stop: number; at?: boolean; total?: number };

export function isHoverPreset(source: string | null): source is HoverPreset {
  return HOVER_PRESETS.some((preset) => preset === source);
}

export type ViProductMaps = { bytes: DataView; productIndex: number; frames: number; pixels: number };

export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 10;

export const container = {
  root: { p: 2, bgcolor: "transparent", color: "inherit", fontFamily: SHOW4DSTEM_UI_FONT, overflow: "visible" },
  imageBox: { bgcolor: "#000", border: "1px solid #444", overflow: "hidden", position: "relative" as const },
};

export const sliderStyles = {
  small: {
    "& .MuiSlider-thumb": { width: 12, height: 12 },
    "& .MuiSlider-rail": { height: 3 },
    "& .MuiSlider-track": { height: 3 },
  },
};

export const CANVAS_SIZE = 480; // Both DP and VI canvases
export const DP_DEFAULT_SIZE = 300; // the diffraction pattern unless sized; the image or scan grid fills the rest of the row
export const MIN_CANVAS_SIZE = 240;
export const SIDE_BY_SIDE_MIN = 160; // panels shrink this far to stay side by side in a narrow notebook

/** A wheel event over a zooming canvas stays there: the page behind it does not scroll. */
export function keepWheelFromPage(event: WheelEvent) {
  event.preventDefault();
}

export const PANEL_GAP = 4; // between the diffraction pattern, the image or scan grid and the FFT
// While a scan arrives the component's state (stats, histogram, the pattern's values) follows this often; the
// pattern and the image themselves are drawn on every animation frame without a render.
export const LIVE_STATE_MS = 250;
// The contrast range of an arriving image is read again this often, from at most this many of its values.
export const LIVE_RANGE_MS = 250;
export const LIVE_RANGE_SAMPLES = 65536;

/** The saved scan's image, to start a new scan's detector image on when it is the same size (not on black). */
export function savedImageUnder(model: { get: (name: string) => unknown }, positions: number): Float32Array | null {
  const bytes = model.get("virtual_image_bytes") as DataView | undefined;
  if (!bytes || bytes.byteLength !== positions * 4 || bytes.byteOffset % 4 !== 0) return null;
  return new Float32Array(bytes.buffer, bytes.byteOffset, positions);
}

export const COMPARE_GRID_DEFAULT_WIDTH = 980;
export const MIN_COMPARE_GRID_WIDTH = 320;
