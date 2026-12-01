import { measuredPointDose } from "./pointDose";
import { LiveScanRegion, type RegionImage } from "./liveScanRegion";
/// <reference types="@webgpu/types" />
import { captureGpuCanvas } from "./captureGpuCanvas";
import { createLatestFrameQueue } from "./latestFrameQueue";
import { chosenFrameIndex, createScanChoice } from "./scanChoice";
import { formatDose, formatMean, formatStat, hasImageStats } from "./statText";
import { diffractionPositionLabel, isLiveFrame, keptScanCount, positionLabelAnchor, retainedComparisonTitle, shortScanName, splitLiveFrameTitle, sourcePathForView, titleNamesScan, virtualImageGridLabel, type PreviewSource } from "./viewLabels";
import { createLiveImage, positionIndices, positionValues, type PositionsMessage } from "./liveImagePositions";
import {
  CONTRAST_PERCENTILES, chosenPercentiles, contrastRangeChoice, handlePositions, percentilesLabel,
  percentilesOfChoice, type Percentiles,
} from "./contrastRange";
import { createDpPointerOwner } from "./dpPointerOwner";
import { createPanelPan, isPanelPan, schedulePanelView, zoomPanelAt } from "./panelPan";
import { createPreviewHover } from "./previewHover";
import * as React from "react";
import { createRender, useModelState, useModel } from "@anywidget/react";
import { readSettledCompareHistogram } from "./settledHistogram";
import Box from "@mui/material/Box";
import Typography from "@mui/material/Typography";
import Stack from "@mui/material/Stack";
import Select from "@mui/material/Select";
import MenuItem from "@mui/material/MenuItem";
import Menu from "@mui/material/Menu";
import Slider from "../shared/Slider";
import Button from "@mui/material/Button";
import Switch from "@mui/material/Switch";
import Tooltip from "@mui/material/Tooltip";
import IconButton from "@mui/material/IconButton";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PauseIcon from "@mui/icons-material/Pause";
import StopIcon from "@mui/icons-material/Stop";
import PanToolOutlinedIcon from "@mui/icons-material/PanToolOutlined";
import FastRewindIcon from "@mui/icons-material/FastRewind";
import FastForwardIcon from "@mui/icons-material/FastForward";
import KeyboardArrowDownIcon from "@mui/icons-material/KeyboardArrowDown";
import KeyboardArrowUpIcon from "@mui/icons-material/KeyboardArrowUp";
import DragIndicatorIcon from "@mui/icons-material/DragIndicator";
import VisibilityOffIcon from "@mui/icons-material/VisibilityOff";
import { useTheme, WIDGET_UI_FONT as SHOW4DSTEM_UI_FONT, WIDGET_TYPOGRAPHY as typography } from "../theme";
import { SPACING, controlRow, compactButton, switchStyles, upwardMenuProps, controlPanel, reorderBadgeSx, panelStarButtonSx } from "../controlStyles";
import { COLORMAPS, COLORMAP_NAMES, GPUColormapEngine, applyColormap, reverseLut } from "../display/colormaps";
import { DisplayFFT, getDisplayFFT, fft2dAsync, fftshift, computeMagnitude, autoEnhanceFFT, nextPow2, applyHannWindow2D, fftClickReadout, zeroPadTopLeft } from "../display/fft";
import { GPUFftDisplayEngine, type FftDisplayOptions } from "../display/fftDisplay";
import { cropMaskedRegion, findFFTPeakBrowser, sampleLineProfileBrowser } from "../display/geometry";
import { computePaddedIdpcCpu, computePaddedIdpcGpuBuffer, isPow2Dims } from "./idpcPadded";
import { reduceComputeFramesByMode, type ScanChunkBuffer } from "./scanRoiReduce";
import { resolveFftClickSnap } from "./fftClickSnap";
import { computeRowColumnMetrics, computeViCanvasSizePx } from "./layoutSizing";
import {
  buildDetectorMask,
  buildFullDetectorMask,
  buildScanMask,
  DetectorCompute,
} from "../.generated/engine/detector/webgpu/backend";
import { isRansBatch, type RansDetectorCompute } from "../.generated/engine/detector/webgpu/rans";
import { RansResidentSeries } from "../.generated/engine/detector/webgpu/rans-series";
import { qemHttpFiles, type QemByteFile } from "../.generated/engine/detector/webgpu/qem-source";
import { currentGPUDevice, getGPUDevice, onGPULost } from "../display/device";
import { readH5MasterInfo, readH5Volume } from "../.generated/engine/io/hdf5/webgpu/h5reader";
import { decodeBslz4Batch, type Bslz4Spec } from "../.generated/engine/io/hdf5/webgpu/bslz4";
import {
  collectShow4DSTEMLocalH5Files,
  loadShow4DSTEMLocalH5MaskedSum,
  loadShow4DSTEMLocalH5Master,
  setShow4DSTEMLocalFiles,
  show4DSTEMHasLocalFiles,
} from "../.generated/engine/io/hdf5/webgpu/local-h5";
import { AllDiffractionGrid } from "./AllDiffractionGrid";
import { collectDroppedFiles, matchQemFiles } from "./localDrop";
import { createResidentHoverReader } from "./residentHover";
import type { Uint32ImageView } from "../display/borrowedImage";
import { latestRegion } from "./latestRegion";
import { detectorChannel, detectorViewId } from "./detectorChannel";
import { connectStreamDisplay, initialStreamPanels, streamPanelChanges } from "./streamDisplay";
import { comparisonImageView, comparisonPanelKey, interactionContext } from "./streamSelection";
import { drawScaleBarHiDPI, drawColorbar, roundToNiceValue } from "../figure";
import { angstromsPerUnit, unitSymbol } from "../units";
import { findDataRange, sliderRange, computeStats, percentileClip } from "../display/stats";
import { displayLog } from "../display/displayMath";
import { downloadBlob, formatNumber, preserveRestoredWidgetModelsOnSave } from "../format";
import { useHideStaticFallback } from "../staticFallback";
import { MetadataSection } from "../widgetInfo";
import { useModelCommLive } from "../shared/commLive";
import { InfoTooltip } from "../shared/InfoTooltip";
import { RenderPathBadge } from "../shared/RenderPathBadge";
import { KeyboardShortcuts } from "../shared/KeyboardShortcuts";
import { HTML_EXPORT_OVERHEAD_BYTES, exportTitleSlug } from "../shared/exportFormat";
import { HTML_PICKER_TYPE, type PendingSave, type SavePickerWindow, pickSaveHandle, useSaveExportPayload } from "../shared/exportSave";
import { pointToSegmentDistance, touchDistance, touchMidpoint } from "../shared/geometry";
import { shouldIgnoreWidgetShortcut } from "../shared/widgetShortcuts";
import { Histogram } from "../shared/Histogram";
import { Subscribe, ValueStore, useChangedState } from "../shared/valueStore";
import {
  CIRCLE_HANDLE_ANGLE,
  detectorPreset,
  canvasToMask,
  clampDetectorCenter,
  grabDetector,
  maskToCanvas,
  resizeDetectorFromPointer,
  type DetectorGrab,
  type DetectorResizeStart,
  type DetectorRoiMode,
} from "./detectorInteraction";
import { upsampledTransform, type UpsampledImage } from "./upsampledImage";
import { createPaintOver, paintedOver } from "./paintOver";
import { blankUnvisited, blankUnvisitedDetail, unvisitedMask, unvisitedPattern } from "./unvisited";
import { streamedProductsOf, type ProductImageMessage } from "./streamedProducts";
import {
  createLiveRows, floatValues, liveImageAvailable, liveInfo, liveShownImage, sameLiveInfo, sampledValues,
  type LiveFrame, type LiveInfo, type RowsMessage,
} from "./liveRows";

// A .qem viewer URL ends in the exported file name, which also names a granted local file.
const qemFileName = (url: string): string => url.slice(url.lastIndexOf("/") + 1);

// The exported page reduces the 4D counts on WebGPU (no JavaScript reducer);
// without an adapter the saved views stay visible and the page says why.
const OFFLINE_NEEDS_WEBGPU =
  "Needs WebGPU: this page computes virtual images and diffraction patterns from the 4D data on WebGPU, " +
  "which this browser does not provide. The images shown were saved at export and do not follow the detector. " +
  "Open the page in a browser with WebGPU (Chrome, Edge or Safari 26) to explore.";

function viSourceLabel(source: string): string {
  if (source === "roi") return "ROI";
  if (source === "DPC_row") return "DPC row";
  if (source === "DPC_col") return "DPC col";
  if (source === "COM_row") return "CoM_r";
  if (source === "COM_col") return "CoM_c";
  if (source === "iDPC") return "iDPC";
  if (source === "Direct") return "Direct ptycho";
  return source;
}

const VI_GPU_SLOT = 41;
const COMPARE_GPU_SLOT_BASE = 60;   // per-panel compare slots: 60, 61, 62, ...
type DpcGpuSource = "DPC_row" | "DPC_col" | "iDPC";
type ViGpuSource = "roi" | DpcGpuSource;
type ViGpuRangeMode = "cpu" | "gpu";
/** The per-image values of the virtual-image stats bar and histogram. */
type ViDisplayValues = {
  stats: number[];
  dataMin: number;
  dataMax: number;
  histogramData: Float32Array | null;
  histogramBins: Float32Array | null;
};
type ViGpuImage = {
  source: ViGpuSource;
  slot: number;
  width: number;
  height: number;
  rangeMode: ViGpuRangeMode;
  rawVersionAfter: number;
};

// DPC products are signed center-of-mass shifts: they share the WebGPU DPC
// path and display on a range symmetric about zero.
function isDpcGpuSource(source: string): source is DpcGpuSource {
  return source === "DPC_row" || source === "DPC_col" || source === "iDPC";
}

type Show4DSTEMModel = ReturnType<typeof useModel>;

const HOVER_PRESETS = ["bf", "abf", "adf"] as const;
type HoverPreset = typeof HOVER_PRESETS[number];
type HoverPrefix = { source: string; scan: string; start: number; stop: number; at?: boolean; total?: number };

function isHoverPreset(source: string | null): source is HoverPreset {
  return HOVER_PRESETS.some(preset => preset === source);
}

/** One read-only preset reduction at a time, scoped to this view and hover. */
function usePresetPreview(
  model: Show4DSTEMModel, preset: HoverPreset | null, scan: string | undefined, frame: number, sourceId: string,
  rows: number, cols: number, detRows: number, detCols: number,
): DataView | null {
  const view = React.useMemo(detectorViewId, []);
  const request = React.useRef(0);
  const pending = React.useRef(0);
  const onResult = React.useRef<((request: number, buffers?: DataView[], prefix?: HoverPrefix) => void) | null>(null);
  const scanRef = React.useRef(scan);
  scanRef.current = scan;
  const context = preset ? [preset, scan ? "live" : sourceId || frame, rows, cols, detRows, detCols].join("|") : "";
  const [preview, setPreview] = React.useState<{ context: string; bytes: DataView } | null>(null);
  React.useEffect(() => {
    if (!preset || !rows || !cols) return;
    let current = 0;
    let timer = 0;
    let tried = 0;
    let latest: { source: string; scan: string; received: number; image: Float32Array } | null = null;
    let refreshMs = 250;
    const send = () => {
      if (!pending.current) {
        pending.current = current = ++request.current;
        tried++;
        const frame = Number(model.get("frame_idx") ?? 0);
        model.send({ type: "show4dstem_preset_preview", view, request: current, preset,
          scan: scanRef.current ?? null, frame, source_id: model.get("_stream_source_ids")?.[frame] ?? "",
          prefix: true, after_source: latest?.source, after: latest?.received,
          shape: [rows, cols, detRows, detCols] });
      }
      timer = window.setTimeout(send, refreshMs);
    };
    onResult.current = (id, buffers, prefix) => {
      if (id !== current) return;
      const bytes = buffers?.[0];
      if (prefix) {
        const { source, scan, start, stop } = prefix;
        const limit = prefix.at ? prefix.total ?? 0 : rows * cols;
        if (!Number.isInteger(start) || !Number.isInteger(stop) || start < 0 || stop <= start || stop > limit) return;
        const values = positionValues(bytes, stop - start);
        const at = prefix.at ? positionIndices(buffers?.[1], stop - start) : null;
        if (prefix.at && !at) return;
        if (!values || (start > 0 && (latest?.source !== source || latest.received !== start))) return;
        if (start === 0) {
          const image = latest && isLiveFrame(latest.scan) && isLiveFrame(scan)
            ? latest.image.slice() : new Float32Array(rows * cols).fill(NaN);
          latest = { source, scan, received: 0, image };
        }
        if (!latest) return;
        if (at) {
          for (let index = 0; index < at.length; index++) latest.image[at[index]] = values[index];
        } else {
          latest.image.set(values, start);
        }
        latest.received = stop;
        refreshMs = 50;
        setPreview({ context, bytes: new DataView(latest.image.buffer) });
      } else if (bytes?.byteLength === rows * cols * 4) {
        setPreview({ context, bytes });
      }
      if (!scanRef.current && (bytes?.byteLength || tried >= 2)) window.clearTimeout(timer);
    };
    timer = window.setTimeout(send, 50);
    return () => {
      window.clearTimeout(timer);
      onResult.current = null;
      setPreview(null);
    };
  }, [model, view, context, preset, rows, cols, detRows, detCols]);
  // Release a request even if the pointer leaves before its result arrives.
  React.useEffect(() => {
    const receive = (message: { type?: string; view?: string; request?: number; prefix?: HoverPrefix }, buffers?: DataView[]) => {
      if (message.type === "show4dstem_preset_preview_result" && message.view === view
          && message.request && message.request === pending.current) {
        pending.current = 0;
        onResult.current?.(message.request, buffers, message.prefix);
      }
    };
    model.on("msg:custom", receive);
    return () => model.off("msg:custom", receive);
  }, [model, view]);
  return context && preview?.context === context ? preview.bytes : null;
}

type ViProductMaps = { bytes: DataView; productIndex: number; frames: number; pixels: number };

/**
 * Locate the precomputed product maps (DPC, iDPC, direct ptychography) Python sent for one VI
 * source: vi_product_maps_bytes holds float32 [label, frame, scan row, scan col].
 * Null when that source has no map, so the caller falls back to the ROI image.
 */
function viProductStreamed(model: Show4DSTEMModel): string[] {
  const streamed = model.get("vi_product_streamed");
  return Array.isArray(streamed) ? streamed as string[] : [];
}

/** One scan's image of a label the kernel streams one scan at a time (`vi_product_streamed`), blank when that
 *  scan has none; null for a label that travels in the stack. */
function viStreamedFrameView(model: Show4DSTEMModel, source: string, frame: number, scanRows: number, scanCols: number): DataView | null {
  if (!viProductStreamed(model).includes(source)) return null;
  const ids = model.get("_stream_source_ids");
  const id = Array.isArray(ids) ? String(ids[frame] ?? "") : "";
  const image = streamedProductsOf(model).image(source, id, scanRows, scanCols);
  return new DataView(image.buffer, image.byteOffset, image.byteLength);
}

function viProductMaps(model: Show4DSTEMModel, source: string, scanRows: number, scanCols: number): ViProductMaps | null {
  const streamed = viProductStreamed(model);
  const labels = (Array.isArray(model.get("vi_product_labels")) ? model.get("vi_product_labels") as string[] : [])
    .filter((label) => !streamed.includes(label));
  const productIndex = labels.indexOf(source);
  if (productIndex < 0) return null;
  const bytes = model.get("vi_product_maps_bytes") as DataView | undefined;
  if (!bytes || bytes.byteLength === 0) return null;
  const frames = Math.max(1, Math.round(Number(model.get("vi_product_map_frames") || 1)));
  return { bytes, productIndex, frames, pixels: Math.max(1, scanRows * scanCols) };
}

/** Byte offset of one frame's map (frame clamped to the stored frames), or null when the payload is too short. */
function viProductMapOffset(maps: ViProductMaps, frame: number): number | null {
  const clampedFrame = maps.frames <= 1 ? 0 : Math.max(0, Math.min(maps.frames - 1, frame));
  const start = ((maps.productIndex * maps.frames + clampedFrame) * maps.pixels) * 4;
  return start + maps.pixels * 4 > maps.bytes.byteLength ? null : start;
}

/** The current frame's product map for the active (or given) VI source, as a view into the shared payload. */
function viProductFrameView(
  model: Show4DSTEMModel,
  scanRows: number,
  scanCols: number,
  sourceOverride?: string,
): DataView | null {
  // Python writes the canonical source names (roi, DPC_row, DPC_col, iDPC, direct ptychography) back to the model.
  const source = sourceOverride ?? model.get("vi_source");
  if (source === "roi") return null;
  const streamedView = viStreamedFrameView(model, source, Math.round(Number(model.get("frame_idx") || 0)), scanRows, scanCols);
  if (streamedView) return streamedView;
  const maps = viProductMaps(model, source, scanRows, scanCols);
  if (!maps) return null;
  const start = viProductMapOffset(maps, Math.round(Number(model.get("frame_idx") || 0)));
  if (start === null) return null;
  return new DataView(maps.bytes.buffer, maps.bytes.byteOffset + start, maps.pixels * 4);
}

/** The active source's product maps for several frames, stacked in panel order for the compare grid. */
function viProductStackForIndices(
  model: Show4DSTEMModel,
  indices: number[],
  scanRows: number,
  scanCols: number,
): DataView | null {
  const source = model.get("vi_source");
  if (source === "roi" || indices.length === 0) return null;
  if (viProductStreamed(model).includes(source)) {
    const pixels = Math.max(1, scanRows * scanCols);
    const stack = new Float32Array(indices.length * pixels);
    for (let slot = 0; slot < indices.length; slot++) {
      const view = viStreamedFrameView(model, source, Math.round(Number(indices[slot]) || 0), scanRows, scanCols)!;
      stack.set(new Float32Array(view.buffer, view.byteOffset, pixels), slot * pixels);
    }
    return new DataView(stack.buffer);
  }
  const maps = viProductMaps(model, source, scanRows, scanCols);
  if (!maps) return null;
  const stack = new Float32Array(indices.length * maps.pixels);
  for (let slot = 0; slot < indices.length; slot++) {
    const start = viProductMapOffset(maps, Math.round(Number(indices[slot]) || 0));
    if (start === null) return null;
    stack.set(new Float32Array(maps.bytes.buffer, maps.bytes.byteOffset + start, maps.pixels), slot * maps.pixels);
  }
  return new DataView(stack.buffer);
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 10;

// Every colormap the display paths paint, as the other widgets offer them.
const COLORMAP_OPTIONS = COLORMAP_NAMES.map((name) => (
  <MenuItem key={name} value={name}>{name.charAt(0).toUpperCase() + name.slice(1)}</MenuItem>
));

/**
 * The device pixel ratio, kept current across browser zoom and a move to
 * another monitor. The HiDPI overlays size their canvases from it, and
 * resizing a canvas clears it, so every overlay must redraw when it changes.
 */
function useDevicePixelRatio(): number {
  const [ratio, setRatio] = React.useState(() => window.devicePixelRatio || 1);
  React.useEffect(() => {
    const query = window.matchMedia(`(resolution: ${ratio}dppx)`);
    const update = () => setRatio(window.devicePixelRatio || 1);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, [ratio]);
  return ratio;
}

// ============================================================================
// UI Styles - component styling helpers
// ============================================================================

const container = {
  root: { p: 2, bgcolor: "transparent", color: "inherit", fontFamily: SHOW4DSTEM_UI_FONT, overflow: "visible" },
  imageBox: { bgcolor: "#000", border: "1px solid #444", overflow: "hidden", position: "relative" as const },
};

const sliderStyles = {
  small: {
    "& .MuiSlider-thumb": { width: 12, height: 12 },
    "& .MuiSlider-rail": { height: 3 },
    "& .MuiSlider-track": { height: 3 },
  },
};

// ============================================================================
// Layout Constants
// ============================================================================

const CANVAS_SIZE = 480;  // Both DP and VI canvases
const DP_DEFAULT_SIZE = 300;  // the diffraction pattern unless sized; the image or scan grid fills the rest of the row
const MIN_CANVAS_SIZE = 240;
const SIDE_BY_SIDE_MIN = 160;  // panels shrink this far to stay side by side in a narrow notebook
/** A wheel event over a zooming canvas stays there: the page behind it does not scroll. */
function keepWheelFromPage(event: WheelEvent) { event.preventDefault(); }

const PANEL_GAP = 4;  // between the diffraction pattern, the image or scan grid and the FFT
// While a scan arrives the component's state (stats, histogram, the pattern's values) follows this often; the
// pattern and the image themselves are drawn on every animation frame without a render.
const LIVE_STATE_MS = 250;
// The contrast range of an arriving image is read again this often, from at most this many of its values.
const LIVE_RANGE_MS = 250;
const LIVE_RANGE_SAMPLES = 65536;

/** The saved scan's image, to start a new scan's detector image on when it is the same size (not on black). */
function savedImageUnder(model: { get: (name: string) => unknown }, positions: number): Float32Array | null {
  const bytes = model.get("virtual_image_bytes") as DataView | undefined;
  if (!bytes || bytes.byteLength !== positions * 4 || bytes.byteOffset % 4 !== 0) return null;
  return new Float32Array(bytes.buffer, bytes.byteOffset, positions);
}
const COMPARE_GRID_DEFAULT_WIDTH = 980;

/** Linear or log display, one small button that says which (11-16: the operator wanted the diffraction pattern
 *  smaller, so its controls had to fit under it; the "Scale" label and its menu took half a row). */
type FftInsetBox = { x: number; y: number };

/** The FFT drawn as a small draggable square over the image (as Show3D and ShowPtycho do), not as a third panel.
 *  Drag to move it, scroll to zoom it, double-click to reset its zoom; the corner button docks it as a panel. */
function FftInset({ offscreen, version, size, panelWidth, panelHeight, box, onBoxChange, onDock, borderColor }: {
  offscreen: React.MutableRefObject<HTMLCanvasElement | null>; version: number; size: number;
  panelWidth: number; panelHeight: number; box: FftInsetBox;
  onBoxChange: (box: FftInsetBox) => void; onDock: () => void; borderColor: string;
}) {
  const canvasRef = React.useRef<HTMLCanvasElement>(null);
  const boxRef = React.useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = React.useState(1);
  React.useLayoutEffect(() => {
    const canvas = canvasRef.current, source = offscreen.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(size * dpr); canvas.height = Math.round(size * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (!source || !source.width) return;
    const scale = canvas.width / Math.max(source.width, source.height) * zoom;
    const w = source.width * scale, h = source.height * scale;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(source, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  }, [offscreen, version, size, zoom]);
  React.useEffect(() => {
    const node = boxRef.current;
    if (!node) return;
    const wheel = (event: WheelEvent) => {
      if (!event.deltaY) return;
      event.preventDefault(); event.stopPropagation();
      const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
      setZoom(value => Math.max(1, Math.min(MAX_ZOOM, value * factor)));
    };
    node.addEventListener("wheel", wheel, { passive: false });
    return () => node.removeEventListener("wheel", wheel);
  }, []);
  const fracW = size / Math.max(1, panelWidth), fracH = size / Math.max(1, panelHeight);
  const onPointerDown = (event: React.PointerEvent) => {
    if (event.button !== 0) return;
    event.preventDefault(); event.stopPropagation();
    const start = { x: event.clientX, y: event.clientY, box };
    const move = (moveEvent: PointerEvent) => {
      onBoxChange({
        x: Math.max(0, Math.min(1 - fracW, start.box.x + (moveEvent.clientX - start.x) / Math.max(1, panelWidth))),
        y: Math.max(0, Math.min(1 - fracH, start.box.y + (moveEvent.clientY - start.y) / Math.max(1, panelHeight))),
      });
    };
    const up = () => { document.removeEventListener("pointermove", move); document.removeEventListener("pointerup", up); };
    document.addEventListener("pointermove", move);
    document.addEventListener("pointerup", up);
  };
  return (
    <Box ref={boxRef} data-show4dstem-fft-inset onPointerDown={onPointerDown}
      onDoubleClick={(event) => { event.stopPropagation(); setZoom(1); }}
      title="FFT: drag to move, scroll to zoom, double-click to reset"
      sx={{ position: "absolute", left: `${Math.max(0, Math.min(1 - fracW, box.x)) * 100}%`, top: `${Math.max(0, Math.min(1 - fracH, box.y)) * 100}%`,
        width: size, height: size, border: `1px solid ${borderColor}`, cursor: "move", touchAction: "none", userSelect: "none", zIndex: 2 }}>
      <canvas ref={canvasRef} aria-label="FFT inset" data-quantem-scientific-output="show4dstem-fft-inset"
        style={{ width: size, height: size, display: "block", imageRendering: "pixelated", pointerEvents: "none" }} />
      <Typography sx={{ position: "absolute", top: 2, left: 4, fontSize: 9, fontFamily: SHOW4DSTEM_UI_FONT, color: "#fff", textShadow: "0 1px 2px #000", lineHeight: 1, pointerEvents: "none" }}>FFT</Typography>
      <Box component="button" aria-label="Dock FFT as a panel" title="Show the FFT as its own panel"
        onPointerDown={(event: React.PointerEvent) => event.stopPropagation()} onClick={onDock}
        sx={{ position: "absolute", top: 1, right: 1, p: 0, width: 14, height: 14, lineHeight: "12px", fontSize: 10, border: "none", bgcolor: "rgba(0,0,0,0.5)", color: "#fff", cursor: "pointer" }}>{"⇲"}</Box>
    </Box>
  );
}

function ScaleToggle({ value, onChange, name }: { value: string; onChange: (mode: "linear" | "log") => void; name: string }) {
  const log = value === "log";
  return (
    <Button size="small" variant="outlined" onClick={() => onChange(log ? "linear" : "log")}
      aria-label={`${name} display scale: ${log ? "log" : "linear"}`}
      title={`Display scale: ${log ? "log" : "linear"}; click for ${log ? "linear" : "log"} (the display only, never the counts)`}
      sx={{ ...compactButton, px: 0.75, lineHeight: 1.4 }}>{log ? "log" : "lin"}</Button>
  );
}
const MIN_COMPARE_GRID_WIDTH = 320;
type Show4DSTEMWindow = SavePickerWindow & {
  showDirectoryPicker?: (options?: { mode?: "read" | "readwrite"; startIn?: string }) => Promise<unknown>;
};

function show4DSTEMGlobalInt(name: string, fallback: number, min: number, max: number): number {
  const value = (globalThis as Record<string, unknown>)[name];
  const raw = value === undefined || value === null || value === "" ? fallback : Number(value);
  const numeric = Number.isFinite(raw) ? Math.round(raw) : fallback;
  return Math.max(min, Math.min(max, numeric));
}

function show4DSTEMOptionalGlobalInt(name: string, min: number, max: number): number | undefined {
  const value = (globalThis as Record<string, unknown>)[name];
  if (value === undefined || value === null || value === "") return undefined;
  const raw = Number(value);
  if (!Number.isFinite(raw)) return undefined;
  return Math.max(min, Math.min(max, Math.round(raw)));
}

function show4DSTEMOptionalGlobalRegion(name: string): readonly [number, number, number, number] | undefined {
  const value = (globalThis as Record<string, unknown>)[name];
  if (value === undefined || value === null || value === "") return undefined;
  const raw = typeof value === "string" ? value.split(",").map((part) => Number(part.trim())) : value;
  if (!Array.isArray(raw) || raw.length !== 4) return undefined;
  const region = raw.map((part) => Math.round(Number(part)));
  if (!region.every((part) => Number.isFinite(part))) return undefined;
  return [region[0], region[1], region[2], region[3]];
}

type HtmlExportKind = "interactive" | "report";
type HtmlDatasetScope = "unhidden" | "current_page" | "starred" | "all";
type HtmlExportDtype = "uint8" | "uint16";
type HtmlInteractivePreset = {
  label: string;
  dtype: HtmlExportDtype;
  detectorBin: number;
  scanBin: number;
  estimatedBytes: number;
};

function makeHtmlExportFilename(
  title: string,
  nFrames: number,
  scanRows: number,
  scanCols: number,
  detRows: number,
  detCols: number,
  dtype: string,
  detectorBin: number,
  scanBin: number,
  exportKind: HtmlExportKind,
  datasetScope: HtmlDatasetScope,
): string {
  const slug = exportTitleSlug(title, "show4dstem");
  const binnedScanRows = Math.max(1, Math.floor(scanRows / scanBin));
  const binnedScanCols = Math.max(1, Math.floor(scanCols / scanBin));
  const binnedRows = Math.max(1, Math.floor(detRows / detectorBin));
  const binnedCols = Math.max(1, Math.floor(detCols / detectorBin));
  const shape = nFrames > 1
    ? `${nFrames}x${binnedScanRows}x${binnedScanCols}x${binnedRows}x${binnedCols}`
    : `${binnedScanRows}x${binnedScanCols}x${binnedRows}x${binnedCols}`;
  const prefix = exportKind === "report" ? `report_${datasetScope}` : dtype;
  return `${slug}_${shape}_${prefix}_scan_bin${scanBin}_detector_bin${detectorBin}.html`;
}

function formatEstimatedHtmlBytes(htmlBytes: number): string {
  const mb = htmlBytes / (1024 * 1024);
  if (mb >= 1000) return `~${(mb / 1024).toFixed(1)} GB`;
  if (mb >= 100) return `~${Math.round(mb)} MB`;
  if (mb >= 10) return `~${mb.toFixed(1)} MB`;
  return `~${mb.toFixed(2)} MB`;
}

function estimateInteractiveHtmlBytes(
  nFrames: number,
  scanRows: number,
  scanCols: number,
  detRows: number,
  detCols: number,
  dtype: HtmlExportDtype,
  detectorBin: number,
  scanBin: number,
): number {
  const binnedScanRows = Math.max(1, Math.floor(scanRows / scanBin));
  const binnedScanCols = Math.max(1, Math.floor(scanCols / scanBin));
  const binnedRows = Math.max(1, Math.floor(detRows / detectorBin));
  const binnedCols = Math.max(1, Math.floor(detCols / detectorBin));
  const bytesPerPixel = dtype === "uint16" ? 2 : 1;
  const payloadBytes = Math.max(0, nFrames) * binnedScanRows * binnedScanCols * binnedRows * binnedCols * bytesPerPixel;
  return Math.max(0, payloadBytes) * 4 / 3 + HTML_EXPORT_OVERHEAD_BYTES;
}

function formatEstimatedHtmlSize(payloadBytes: number): string {
  return formatEstimatedHtmlBytes(Math.max(0, payloadBytes) * 4 / 3 + HTML_EXPORT_OVERHEAD_BYTES);
}

// Theme-aware ROI colors for DP detector overlay
interface RoiColors {
  stroke: string;
  strokeDragging: string;
  fill: string;
  fillDragging: string;
  handleFill: string;
  innerStroke: string;
  innerStrokeDragging: string;
  innerHandleFill: string;
  textColor: string;
}
const DARK_ROI_COLORS: RoiColors = {
  stroke: "rgba(0, 255, 0, 0.9)",
  strokeDragging: "rgba(255, 255, 0, 0.9)",
  fill: "rgba(0, 255, 0, 0.12)",
  fillDragging: "rgba(255, 255, 0, 0.12)",
  handleFill: "rgba(0, 255, 0, 0.8)",
  innerStroke: "rgba(0, 220, 255, 0.9)",
  innerStrokeDragging: "rgba(255, 200, 0, 0.9)",
  innerHandleFill: "rgba(0, 220, 255, 0.8)",
  textColor: "#0f0",
};
const LIGHT_ROI_COLORS: RoiColors = {
  stroke: "rgba(0, 140, 0, 0.9)",
  strokeDragging: "rgba(200, 160, 0, 0.9)",
  fill: "rgba(0, 140, 0, 0.15)",
  fillDragging: "rgba(200, 160, 0, 0.15)",
  handleFill: "rgba(0, 140, 0, 0.85)",
  innerStroke: "rgba(0, 160, 200, 0.9)",
  innerStrokeDragging: "rgba(200, 160, 0, 0.9)",
  innerHandleFill: "rgba(0, 160, 200, 0.85)",
  textColor: "#0a0",
};

// Button colors of the image sources: the detector presets and the product maps.
const VI_SOURCE_COLORS: Record<string, { dark: string; light: string }> = {
  bf: { dark: DARK_ROI_COLORS.textColor, light: LIGHT_ROI_COLORS.textColor },
  abf: { dark: "#44aaff", light: "#1769aa" },
  adf: { dark: "#ffaa44", light: "#9a5a00" },
  DPC_row: { dark: "#38bdf8", light: "#0369a1" },
  DPC_col: { dark: "#a78bfa", light: "#6d28d9" },
  COM_row: { dark: "#38bdf8", light: "#0369a1" },
  COM_col: { dark: "#a78bfa", light: "#6d28d9" },
  DPC: { dark: "#2dd4bf", light: "#0f766e" },
  iDPC: { dark: "#2dd4bf", light: "#0f766e" },
  Direct: { dark: "#f472b6", light: "#be185d" },
};

function viSourceDisplayColor(source: string, themeName: string): string {
  const palette = VI_SOURCE_COLORS[source];
  return themeName === "light" ? palette.light : palette.dark;
}

// Interaction constants
const RESIZE_HIT_AREA_PX = 10;



/** A d-spacing measured in the scan's unit, as a label in Å or nm, or in the scan's own unit (px) when it is not a length. */
function formatDSpacing(dSpacing: number, unit: string): string {
  const angstroms = angstromsPerUnit(unit);
  if (angstroms === undefined) return `${dSpacing.toFixed(2)} ${unitSymbol(unit)}`;
  const spacing = dSpacing * angstroms;
  return spacing >= 10 ? `${(spacing / 10).toFixed(2)} nm` : `${spacing.toFixed(2)} \u00C5`;
}

/** A spatial frequency measured in inverse scan units, as a label in Å⁻¹ or in the scan's inverse unit. */
function formatSpatialFrequency(frequency: number, unit: string): string {
  const angstroms = angstromsPerUnit(unit);
  if (angstroms === undefined) return `${frequency.toFixed(4)} ${unitSymbol(unit)}\u207B\u00B9`;
  return `${(frequency / angstroms).toFixed(4)} \u00C5\u207B\u00B9`;
}

// Search radius (FFT pixels) that snaps a click to the nearest Bragg spot,
// refined to a sub-pixel centroid.
const FFT_SNAP_RADIUS = 5;

/**
 * Draw VI crosshair on high-DPI canvas (crisp regardless of image resolution)
 * Note: Does NOT clear canvas - should be called after drawScaleBarHiDPI
 */
function drawViPositionMarker(
  canvas: HTMLCanvasElement,
  dpr: number,
  posRow: number,  // Position in image coordinates
  posCol: number,
  zoom: number,
  panX: number,
  panY: number,
  imageWidth: number,
  imageHeight: number,
  isDragging: boolean,
  showLabel: boolean = true,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);

  const cssWidth = canvas.width / dpr;
  const cssHeight = canvas.height / dpr;
  const scaleX = cssWidth / imageWidth;
  const scaleY = cssHeight / imageHeight;

  // posRow/posCol are integer scan indices. Center the crosshair on the SAMPLED
  // pixel (+0.5) so it sits in the middle of the scan position the CBED came from,
  // not at the pixel corner - otherwise on a zoomed coarse grid it reads as
  // ambiguous between two adjacent positions.
  const cellRow = Math.round(posRow);
  const cellCol = Math.round(posCol);
  const screenX = (cellCol + 0.5) * zoom * scaleX + panX * scaleX;
  const screenY = (cellRow + 0.5) * zoom * scaleY + panY * scaleY;

  // Simple crosshair (no circle)
  const crosshairSize = 12;
  const lineWidth = 1.5;

  ctx.shadowColor = "rgba(0, 0, 0, 0.5)";
  ctx.shadowBlur = 2;
  ctx.shadowOffsetX = 1;
  ctx.shadowOffsetY = 1;

  ctx.strokeStyle = isDragging ? "rgba(255, 255, 0, 0.9)" : "rgba(255, 100, 100, 0.9)";
  ctx.lineWidth = lineWidth;

  ctx.beginPath();
  ctx.moveTo(screenX - crosshairSize, screenY);
  ctx.lineTo(screenX + crosshairSize, screenY);
  ctx.moveTo(screenX, screenY - crosshairSize);
  ctx.lineTo(screenX, screenY + crosshairSize);
  ctx.stroke();

  if (showLabel) {
    // Label the exact scan position (row, col) so the scientist knows which
    // position the diffraction pattern was sampled from.
    const label = `(${cellRow}, ${cellCol})`;
    ctx.shadowBlur = 0;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 0;
    ctx.font = `11px ${SHOW4DSTEM_UI_FONT}`;
    ctx.textBaseline = "bottom";
    const textWidth = ctx.measureText(label).width;
    const { x: labelX, y: labelY } = positionLabelAnchor(screenX, screenY, textWidth, cssWidth, cssHeight, crosshairSize + 4);
    ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
    ctx.fillRect(labelX - 2, labelY - 12, textWidth + 4, 13);
    ctx.fillStyle = isDragging ? "rgba(255, 255, 0, 0.95)" : "rgba(255, 160, 160, 0.95)";
    ctx.fillText(label, labelX, labelY);
  }

  ctx.restore();
}

/**
 * Draw VI ROI overlay on high-DPI canvas for real-space region selection
 * Note: Does NOT clear canvas - should be called after drawViPositionMarker
 */
function drawViRoiOverlayHiDPI(
  canvas: HTMLCanvasElement,
  dpr: number,
  roiMode: string,
  centerRow: number,
  centerCol: number,
  radius: number,
  roiWidth: number,
  roiHeight: number,
  zoom: number,
  panX: number,
  panY: number,
  imageWidth: number,
  imageHeight: number,
  isDragging: boolean,
  isDraggingResize: boolean,
  isHoveringResize: boolean
) {
  if (roiMode === "off") return;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);

  const cssWidth = canvas.width / dpr;
  const cssHeight = canvas.height / dpr;
  const scaleX = cssWidth / imageWidth;
  const scaleY = cssHeight / imageHeight;

  // Scan-ROI center to CSS pixels, at the center of the scan pixel it selects (row→screenY, col→screenX)
  const screenX = maskToCanvas(centerCol, zoom, panX) * scaleX;
  const screenY = maskToCanvas(centerRow, zoom, panY) * scaleY;

  const lineWidth = 2.5;
  const crosshairSize = 10;
  const handleRadius = 6;

  ctx.shadowColor = "rgba(0, 0, 0, 0.4)";
  ctx.shadowBlur = 2;
  ctx.shadowOffsetX = 1;
  ctx.shadowOffsetY = 1;

  // Purple handles keep the scan ROI distinct from the green detector ROI.
  const drawResizeHandle = (handleX: number, handleY: number) => {
    let handleFill: string;
    let handleStroke: string;

    if (isDraggingResize) {
      handleFill = "rgba(180, 100, 255, 1)";
      handleStroke = "rgba(255, 255, 255, 1)";
    } else if (isHoveringResize) {
      handleFill = "rgba(220, 150, 255, 1)";
      handleStroke = "rgba(255, 255, 255, 1)";
    } else {
      handleFill = "rgba(160, 80, 255, 0.8)";
      handleStroke = "rgba(255, 255, 255, 0.8)";
    }
    ctx.beginPath();
    ctx.arc(handleX, handleY, handleRadius, 0, 2 * Math.PI);
    ctx.fillStyle = handleFill;
    ctx.fill();
    ctx.strokeStyle = handleStroke;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  };

  const drawCenterCrosshair = () => {
    ctx.strokeStyle = isDragging ? "rgba(255, 200, 0, 0.9)" : "rgba(180, 80, 255, 0.9)";
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(screenX - crosshairSize, screenY);
    ctx.lineTo(screenX + crosshairSize, screenY);
    ctx.moveTo(screenX, screenY - crosshairSize);
    ctx.lineTo(screenX, screenY + crosshairSize);
    ctx.stroke();
  };

  // Purple/magenta color for VI ROI to differentiate from green DP detector
  const strokeColor = isDragging ? "rgba(255, 200, 0, 0.9)" : "rgba(180, 80, 255, 0.9)";
  const fillColor = isDragging ? "rgba(255, 200, 0, 0.15)" : "rgba(180, 80, 255, 0.15)";

  if (roiMode === "circle" && radius > 0) {
    const screenRadiusX = radius * zoom * scaleX;
    const screenRadiusY = radius * zoom * scaleY;

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.ellipse(screenX, screenY, screenRadiusX, screenRadiusY, 0, 0, 2 * Math.PI);
    ctx.stroke();

    ctx.fillStyle = fillColor;
    ctx.fill();

    drawCenterCrosshair();

    // Resize handle at 45° diagonal
    const handleOffsetX = screenRadiusX * CIRCLE_HANDLE_ANGLE;
    const handleOffsetY = screenRadiusY * CIRCLE_HANDLE_ANGLE;
    drawResizeHandle(screenX + handleOffsetX, screenY + handleOffsetY);

  } else if (roiMode === "square" && radius > 0) {
    // Square uses radius as half-size
    const screenHalfW = radius * zoom * scaleX;
    const screenHalfH = radius * zoom * scaleY;
    const left = screenX - screenHalfW;
    const top = screenY - screenHalfH;

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.rect(left, top, screenHalfW * 2, screenHalfH * 2);
    ctx.stroke();

    ctx.fillStyle = fillColor;
    ctx.fill();

    drawCenterCrosshair();
    drawResizeHandle(screenX + screenHalfW, screenY + screenHalfH);

  } else if (roiMode === "rect" && roiWidth > 0 && roiHeight > 0) {
    const screenHalfW = (roiWidth / 2) * zoom * scaleX;
    const screenHalfH = (roiHeight / 2) * zoom * scaleY;
    const left = screenX - screenHalfW;
    const top = screenY - screenHalfH;

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.rect(left, top, screenHalfW * 2, screenHalfH * 2);
    ctx.stroke();

    ctx.fillStyle = fillColor;
    ctx.fill();

    drawCenterCrosshair();
    drawResizeHandle(screenX + screenHalfW, screenY + screenHalfH);
  }

  ctx.restore();
}

/**
 * Draw DP crosshair on high-DPI canvas (crisp regardless of detector resolution)
 * Note: Does NOT clear canvas - should be called after drawScaleBarHiDPI
 */
/** Red rings on the diffraction pattern at the detector pixels the scan's mask excluded (filled at the receiver). */
function drawMaskedPixelsHiDPI(
  canvas: HTMLCanvasElement, dpr: number, pixels: number[][], zoom: number, panX: number, panY: number,
  detWidth: number, detHeight: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx || !pixels.length) return;
  ctx.save();
  ctx.scale(dpr, dpr);
  const scaleX = canvas.width / dpr / detWidth;
  const scaleY = canvas.height / dpr / detHeight;
  const radius = Math.max(4, 0.8 * zoom * scaleX);
  ctx.strokeStyle = "#ff3b30";
  ctx.lineWidth = 1.5;
  for (const [row, col] of pixels) {
    ctx.beginPath();
    ctx.arc(maskToCanvas(col, zoom, panX) * scaleX, maskToCanvas(row, zoom, panY) * scaleY, radius, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.restore();
}

function drawDpCrosshairHiDPI(
  canvas: HTMLCanvasElement,
  dpr: number,
  kCol: number,  // Column position in detector coordinates
  kRow: number,  // Row position in detector coordinates
  zoom: number,
  panX: number,
  panY: number,
  detWidth: number,
  detHeight: number,
  isDragging: boolean,
  roiColors: RoiColors = DARK_ROI_COLORS
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);

  const cssWidth = canvas.width / dpr;
  const cssHeight = canvas.height / dpr;
  // Use separate X/Y scale factors (canvas stretches to fill container)
  const scaleX = cssWidth / detWidth;
  const scaleY = cssHeight / detHeight;

  // Detector coordinates to CSS pixels, at the center of the pixel the mask selects
  const screenX = maskToCanvas(kCol, zoom, panX) * scaleX;
  const screenY = maskToCanvas(kRow, zoom, panY) * scaleY;
  
  // Fixed UI sizes in CSS pixels (consistent with VI crosshair)
  const crosshairSize = 18;
  const lineWidth = 3;
  const dotRadius = 6;
  
  ctx.shadowColor = "rgba(0, 0, 0, 0.5)";
  ctx.shadowBlur = 2;
  ctx.shadowOffsetX = 1;
  ctx.shadowOffsetY = 1;
  
  ctx.strokeStyle = isDragging ? roiColors.strokeDragging : roiColors.stroke;
  ctx.lineWidth = lineWidth;
  
  ctx.beginPath();
  ctx.moveTo(screenX - crosshairSize, screenY);
  ctx.lineTo(screenX + crosshairSize, screenY);
  ctx.moveTo(screenX, screenY - crosshairSize);
  ctx.lineTo(screenX, screenY + crosshairSize);
  ctx.stroke();
  
  ctx.beginPath();
  ctx.arc(screenX, screenY, dotRadius, 0, 2 * Math.PI);
  ctx.stroke();
  
  ctx.restore();
}

/**
 * Draw ROI overlay (circle, square, rect, annular) on high-DPI canvas
 * Note: Does NOT clear canvas - should be called after drawScaleBarHiDPI
 */
function drawRoiOverlayHiDPI(
  canvas: HTMLCanvasElement,
  dpr: number,
  roiMode: string,
  centerCol: number,
  centerRow: number,
  radius: number,
  radiusInner: number,
  roiWidth: number,
  roiHeight: number,
  zoom: number,
  panX: number,
  panY: number,
  detWidth: number,
  detHeight: number,
  isDragging: boolean,
  isDraggingResize: boolean,
  isDraggingResizeInner: boolean,
  isHoveringResize: boolean,
  isHoveringResizeInner: boolean,
  roiColors: RoiColors = DARK_ROI_COLORS
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);

  const cssWidth = canvas.width / dpr;
  const cssHeight = canvas.height / dpr;
  // Use separate X/Y scale factors (canvas stretches to fill container)
  const scaleX = cssWidth / detWidth;
  const scaleY = cssHeight / detHeight;

  // Detector coordinates to CSS pixels: the mask centers pixel i at i, the image draws it over [i, i + 1)
  const screenX = maskToCanvas(centerCol, zoom, panX) * scaleX;
  const screenY = maskToCanvas(centerRow, zoom, panY) * scaleY;
  
  // Fixed UI sizes in CSS pixels
  const lineWidth = 2.5;
  const crosshairSizeSmall = 10;
  const handleRadius = 6;
  
  ctx.shadowColor = "rgba(0, 0, 0, 0.4)";
  ctx.shadowBlur = 2;
  ctx.shadowOffsetX = 1;
  ctx.shadowOffsetY = 1;
  
  const drawResizeHandle = (handleX: number, handleY: number, isInner: boolean = false) => {
    let handleFill: string;
    let handleStroke: string;
    const dragging = isInner ? isDraggingResizeInner : isDraggingResize;
    const hovering = isInner ? isHoveringResizeInner : isHoveringResize;
    
    if (dragging) {
      handleFill = "rgba(0, 200, 255, 1)";
      handleStroke = "rgba(255, 255, 255, 1)";
    } else if (hovering) {
      handleFill = "rgba(255, 100, 100, 1)";
      handleStroke = "rgba(255, 255, 255, 1)";
    } else {
      handleFill = isInner ? roiColors.innerHandleFill : roiColors.handleFill;
      handleStroke = "rgba(255, 255, 255, 0.8)";
    }
    ctx.beginPath();
    ctx.arc(handleX, handleY, handleRadius, 0, 2 * Math.PI);
    ctx.fillStyle = handleFill;
    ctx.fill();
    ctx.strokeStyle = handleStroke;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  };
  
  const drawCenterCrosshair = () => {
    ctx.strokeStyle = isDragging ? roiColors.strokeDragging : roiColors.stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(screenX - crosshairSizeSmall, screenY);
    ctx.lineTo(screenX + crosshairSizeSmall, screenY);
    ctx.moveTo(screenX, screenY - crosshairSizeSmall);
    ctx.lineTo(screenX, screenY + crosshairSizeSmall);
    ctx.stroke();
  };
  
  if (roiMode === "circle" && radius > 0) {
    // Use separate X/Y radii for ellipse (handles non-square detectors)
    const screenRadiusX = radius * zoom * scaleX;
    const screenRadiusY = radius * zoom * scaleY;

    // Draw ellipse (becomes circle if scaleX === scaleY)
    ctx.strokeStyle = isDragging ? roiColors.strokeDragging : roiColors.stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.ellipse(screenX, screenY, screenRadiusX, screenRadiusY, 0, 0, 2 * Math.PI);
    ctx.stroke();

    ctx.fillStyle = isDragging ? roiColors.fillDragging : roiColors.fill;
    ctx.fill();

    drawCenterCrosshair();

    // Resize handle at 45° diagonal
    const handleOffsetX = screenRadiusX * CIRCLE_HANDLE_ANGLE;
    const handleOffsetY = screenRadiusY * CIRCLE_HANDLE_ANGLE;
    drawResizeHandle(screenX + handleOffsetX, screenY + handleOffsetY);

  } else if (roiMode === "square" && radius > 0) {
    // Square in detector space uses same half-size in both dimensions
    const screenHalfW = radius * zoom * scaleX;
    const screenHalfH = radius * zoom * scaleY;
    const left = screenX - screenHalfW;
    const top = screenY - screenHalfH;

    ctx.strokeStyle = isDragging ? roiColors.strokeDragging : roiColors.stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.rect(left, top, screenHalfW * 2, screenHalfH * 2);
    ctx.stroke();

    ctx.fillStyle = isDragging ? roiColors.fillDragging : roiColors.fill;
    ctx.fill();

    drawCenterCrosshair();
    drawResizeHandle(screenX + screenHalfW, screenY + screenHalfH);

  } else if (roiMode === "rect" && roiWidth > 0 && roiHeight > 0) {
    const screenHalfW = (roiWidth / 2) * zoom * scaleX;
    const screenHalfH = (roiHeight / 2) * zoom * scaleY;
    const left = screenX - screenHalfW;
    const top = screenY - screenHalfH;

    ctx.strokeStyle = isDragging ? roiColors.strokeDragging : roiColors.stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.rect(left, top, screenHalfW * 2, screenHalfH * 2);
    ctx.stroke();

    ctx.fillStyle = isDragging ? roiColors.fillDragging : roiColors.fill;
    ctx.fill();

    drawCenterCrosshair();
    drawResizeHandle(screenX + screenHalfW, screenY + screenHalfH);

  } else if (roiMode === "annular" && radius > 0) {
    // Use separate X/Y radii for ellipses
    const screenRadiusOuterX = radius * zoom * scaleX;
    const screenRadiusOuterY = radius * zoom * scaleY;
    const screenRadiusInnerX = (radiusInner || 0) * zoom * scaleX;
    const screenRadiusInnerY = (radiusInner || 0) * zoom * scaleY;

    ctx.strokeStyle = isDragging ? roiColors.strokeDragging : roiColors.stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.ellipse(screenX, screenY, screenRadiusOuterX, screenRadiusOuterY, 0, 0, 2 * Math.PI);
    ctx.stroke();

    ctx.strokeStyle = isDragging ? roiColors.innerStrokeDragging : roiColors.innerStroke;
    ctx.beginPath();
    ctx.ellipse(screenX, screenY, screenRadiusInnerX, screenRadiusInnerY, 0, 0, 2 * Math.PI);
    ctx.stroke();

    // Fill annular region
    ctx.fillStyle = isDragging ? roiColors.fillDragging : roiColors.fill;
    ctx.beginPath();
    ctx.ellipse(screenX, screenY, screenRadiusOuterX, screenRadiusOuterY, 0, 0, 2 * Math.PI);
    ctx.ellipse(screenX, screenY, screenRadiusInnerX, screenRadiusInnerY, 0, 0, 2 * Math.PI, true);
    ctx.fill();

    drawCenterCrosshair();

    // Outer handle at 45° diagonal
    const handleOffsetOuterX = screenRadiusOuterX * CIRCLE_HANDLE_ANGLE;
    const handleOffsetOuterY = screenRadiusOuterY * CIRCLE_HANDLE_ANGLE;
    drawResizeHandle(screenX + handleOffsetOuterX, screenY + handleOffsetOuterY);

    // Inner handle at 45° diagonal
    const handleOffsetInnerX = screenRadiusInnerX * CIRCLE_HANDLE_ANGLE;
    const handleOffsetInnerY = screenRadiusInnerY * CIRCLE_HANDLE_ANGLE;
    drawResizeHandle(screenX + handleOffsetInnerX, screenY + handleOffsetInnerY, true);
  }
  
  ctx.restore();
}

/**
 * Draw a profile line on a HiDPI overlay: both endpoints, the line between
 * them and, for a profile wider than one pixel, the dashed band it averages.
 * Points use the sampler's convention (pixel i centered at i), so they are
 * drawn on the centers of the pixels the profile reads. The DP and VI panels
 * share it so both profiles look the same.
 */
function drawProfileOverlay(
  canvas: HTMLCanvasElement,
  dpr: number,
  points: { row: number; col: number }[],
  width: number,
  zoom: number,
  panX: number,
  panY: number,
  imageWidth: number,
  imageHeight: number,
  color: string,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.save();
  ctx.scale(dpr, dpr);
  const scaleX = canvas.width / dpr / imageWidth;
  const scaleY = canvas.height / dpr / imageHeight;
  const toScreenX = (col: number) => maskToCanvas(col, zoom, panX) * scaleX;
  const toScreenY = (row: number) => maskToCanvas(row, zoom, panY) * scaleY;
  const [first, second] = points;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(toScreenX(first.col), toScreenY(first.row), 4, 0, Math.PI * 2);
  ctx.fill();
  if (second) {
    const colDelta = second.col - first.col;
    const rowDelta = second.row - first.row;
    const lineLength = Math.sqrt(colDelta * colDelta + rowDelta * rowDelta);
    if (width > 1 && lineLength > 0) {
      const halfWidth = (width - 1) / 2;
      const perpRow = -colDelta / lineLength * halfWidth;
      const perpCol = rowDelta / lineLength * halfWidth;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(toScreenX(first.col + perpCol), toScreenY(first.row + perpRow));
      ctx.lineTo(toScreenX(second.col + perpCol), toScreenY(second.row + perpRow));
      ctx.lineTo(toScreenX(second.col - perpCol), toScreenY(second.row - perpRow));
      ctx.lineTo(toScreenX(first.col - perpCol), toScreenY(first.row - perpRow));
      ctx.closePath();
      // A translucent fill through globalAlpha: appending an alpha byte to a
      // 3-digit color such as "#5af" makes an invalid color, which fills opaque.
      ctx.globalAlpha = 0.125;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(toScreenX(first.col), toScreenY(first.row));
    ctx.lineTo(toScreenX(second.col), toScreenY(second.row));
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(toScreenX(second.col), toScreenY(second.row), 4, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Signed float32 log1p of every value, as the WGSL display shaders apply it
 * (displayLog). The histogram, the contrast range and the Canvas2D image use
 * it so they agree with the WebGPU image on signed data (DPC, phase); a log of
 * the clamped value would map every negative pixel to zero.
 */
function displayLogScale(values: Float32Array, buffer?: Float32Array | null): Float32Array {
  const scaled = buffer && buffer.length >= values.length ? buffer.subarray(0, values.length) : new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) scaled[i] = displayLog(values[i]);
  return scaled;
}

/**
 * Copy a rows x cols image into the top-left corner of a zeroed padRows x
 * padCols buffer. fft2d needs power-of-two sides and would otherwise truncate
 * the frequency content of the image.
 */
/**
 * Dispose the oldest resident detector volumes until at most `limit` remain,
 * never the one just loaded nor the one on screen. Map order is load order, so
 * the earliest-loaded other volume goes first; this bounds GPU memory when
 * scrubbing through more datasets than fit at once.
 */
function evictOldVolumes(cache: Map<number, DetectorCompute>, limit: number, loaded: number, active: number) {
  while (cache.size > limit) {
    const oldest = [...cache.keys()].find((index) => index !== loaded && index !== active);
    if (oldest === undefined) break;
    cache.get(oldest)!.dispose();
    cache.delete(oldest);
  }
}

/** A profile-line drag: the pointer at the press and both endpoints at that moment. */
type ProfileLineDrag = { row: number; col: number; p0: { row: number; col: number }; p1: { row: number; col: number } };

/**
 * Move both profile endpoints by the pointer's offset from the press, clamped
 * so the whole line stays inside a rows x cols image; otherwise a drag past the
 * edge would push an endpoint off the data the sampler reads.
 */
function dragProfileLine(drag: ProfileLineDrag, pointerRow: number, pointerCol: number, rows: number, cols: number) {
  let deltaRow = pointerRow - drag.row;
  let deltaCol = pointerCol - drag.col;
  const minRow = Math.min(drag.p0.row, drag.p1.row);
  const maxRow = Math.max(drag.p0.row, drag.p1.row);
  const minCol = Math.min(drag.p0.col, drag.p1.col);
  const maxCol = Math.max(drag.p0.col, drag.p1.col);
  deltaRow = Math.max(deltaRow, -minRow);
  deltaRow = Math.min(deltaRow, (rows - 1) - maxRow);
  deltaCol = Math.max(deltaCol, -minCol);
  deltaCol = Math.min(deltaCol, (cols - 1) - maxCol);
  return [
    { row: drag.p0.row + deltaRow, col: drag.p0.col + deltaCol },
    { row: drag.p1.row + deltaRow, col: drag.p1.col + deltaCol },
  ];
}

type ProfileLayout = {
  padLeft: number; plotW: number; padTop: number; plotH: number;
  valueMin: number; valueMax: number; totalDist: number; xUnit: string;
};

/**
 * Paint a line-profile sparkline (axes, curve, distance ticks, min/max labels)
 * on a HiDPI canvas. Returns the painted image and plot layout that the hover
 * readout restores and maps the pointer through, or null after painting the
 * empty-state hint when there are fewer than two samples. `distance` is the
 * line length with its unit; null labels the axis in samples. The DP and VI
 * profiles share it so both panels read the same.
 */
function drawProfileSparkline(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  cssW: number,
  cssH: number,
  data: Float32Array | null,
  distance: { total: number; unit: string } | null,
  emptyHint: string,
  isDark: boolean,
  accent: string,
): { base: ImageData; layout: ProfileLayout } | null {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = cssW * dpr;
  canvas.height = cssH * dpr;
  ctx.scale(dpr, dpr);

  ctx.fillStyle = isDark ? "#1a1a1a" : "#f0f0f0";
  ctx.fillRect(0, 0, cssW, cssH);

  if (!data || data.length < 2) {
    ctx.font = "10px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillStyle = isDark ? "#555" : "#999";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyHint, cssW / 2, cssH / 2);
    return null;
  }

  const padLeft = 40;
  const padRight = 8;
  const padTop = 6;
  const padBottom = 18;
  const plotW = cssW - padLeft - padRight;
  const plotH = cssH - padTop - padBottom;

  let valueMin = Infinity, valueMax = -Infinity;
  for (let i = 0; i < data.length; i++) {
    if (data[i] < valueMin) valueMin = data[i];
    if (data[i] > valueMax) valueMax = data[i];
  }
  const range = valueMax - valueMin || 1;

  // X-axis: calibrated line length, or sample count when the caller has none
  const totalDist = distance ? distance.total : data.length - 1;
  const xUnit = distance ? distance.unit : "px";

  ctx.strokeStyle = isDark ? "#555" : "#bbb";
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  ctx.moveTo(padLeft, padTop);
  ctx.lineTo(padLeft, padTop + plotH);
  ctx.lineTo(padLeft + plotW, padTop + plotH);
  ctx.stroke();

  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < data.length; i++) {
    const x = padLeft + (i / (data.length - 1)) * plotW;
    const y = padTop + plotH - ((data[i] - valueMin) / range) * plotH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  const tickY = padTop + plotH;
  ctx.strokeStyle = isDark ? "#555" : "#bbb";
  ctx.lineWidth = 0.5;
  const idealTicks = Math.max(2, Math.floor(plotW / 70));
  const tickStep = roundToNiceValue(totalDist / idealTicks);
  ctx.font = "9px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = isDark ? "#888" : "#666";
  ctx.textBaseline = "top";
  const ticks: number[] = [];
  for (let tick = 0; tick <= totalDist + tickStep * 0.01; tick += tickStep) {
    if (tick > totalDist * 1.001) break;
    ticks.push(tick);
  }
  for (let i = 0; i < ticks.length; i++) {
    const tick = ticks[i];
    const frac = totalDist > 0 ? tick / totalDist : 0;
    const x = padLeft + frac * plotW;
    ctx.beginPath(); ctx.moveTo(x, tickY); ctx.lineTo(x, tickY + 3); ctx.stroke();
    ctx.textAlign = frac < 0.05 ? "left" : frac > 0.95 ? "right" : "center";
    const label = tick % 1 === 0 ? tick.toFixed(0) : tick.toFixed(1);
    ctx.fillText(i === ticks.length - 1 ? `${label} ${xUnit}` : label, x, tickY + 4);
  }

  // Y-axis min/max labels (left margin)
  ctx.font = "9px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = isDark ? "#888" : "#666";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(formatNumber(valueMax), 2, padTop);
  ctx.textBaseline = "bottom";
  ctx.fillText(formatNumber(valueMin), 2, padTop + plotH);

  return {
    base: ctx.getImageData(0, 0, canvas.width, canvas.height),
    layout: { padLeft, plotW, padTop, plotH, valueMin, valueMax, totalDist, xUnit },
  };
}

/**
 * Redraw a profile sparkline's base image, then the hover crosshair, the dot on
 * the curve and the value/distance readout at CSS x position `cssX`. Outside the
 * plot area only the base image is restored, which clears a stale readout.
 */
function drawProfileHover(
  ctx: CanvasRenderingContext2D,
  base: ImageData,
  layout: ProfileLayout,
  data: Float32Array,
  cssX: number,
  isDark: boolean,
  accent: string,
) {
  const { padLeft, plotW, padTop, plotH, valueMin, valueMax, totalDist, xUnit } = layout;
  const range = valueMax - valueMin || 1;

  ctx.putImageData(base, 0, 0);

  if (cssX < padLeft || cssX > padLeft + plotW) return;
  const frac = (cssX - padLeft) / plotW;

  const dpr = window.devicePixelRatio || 1;
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.strokeStyle = isDark ? "rgba(255,255,255,0.3)" : "rgba(0,0,0,0.3)";
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(cssX, padTop);
  ctx.lineTo(cssX, padTop + plotH);
  ctx.stroke();
  ctx.setLineDash([]);

  const sampleIndex = Math.min(data.length - 1, Math.max(0, Math.round(frac * (data.length - 1))));
  const value = data[sampleIndex];
  const y = padTop + plotH - ((value - valueMin) / range) * plotH;
  ctx.fillStyle = accent;
  ctx.beginPath();
  ctx.arc(cssX, y, 3, 0, Math.PI * 2);
  ctx.fill();

  const hoverDistance = frac * totalDist;
  const label = `${formatNumber(value)}  @  ${hoverDistance.toFixed(1)} ${xUnit}`;
  ctx.font = "bold 9px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  const textWidth = ctx.measureText(label).width;
  const labelX = Math.min(cssX + 6, padLeft + plotW - textWidth - 2);
  const labelY = padTop + 2;
  ctx.fillStyle = isDark ? "rgba(0,0,0,0.7)" : "rgba(255,255,255,0.8)";
  ctx.fillRect(labelX - 2, labelY - 1, textWidth + 4, 11);
  ctx.fillStyle = isDark ? "#fff" : "#000";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(label, labelX, labelY);

  ctx.restore();
}

/** Restore a profile sparkline's base image so the hover readout disappears when the pointer leaves. */
function restoreProfileBase(canvas: HTMLCanvasElement | null, base: ImageData | null) {
  if (!canvas || !base) return;
  canvas.getContext("2d")?.putImageData(base, 0, 0);
}

interface CompareVirtualGridProps {
  kind?: "virtual" | "diffraction";
  // The exact uint32 counts of a GPU-resident panel, for its hover readout;
  // null while the panel's image is being recomputed.
  residentCountView?: (frame: number) => { view: Uint32ImageView; isCurrent: () => boolean } | null;
  // Kernel-backed GPU slots are uploaded from these same scalar buffers.
  gpuBytesCurrent?: boolean;
  // While a series loads, every requested panel keeps its tile, so a ready
  // image never moves under the pointer and the others show they are coming.
  sourceLoading?: boolean;
  scanRegion?: {mode: string; row: number; col: number; radius: number; width: number; height: number};
  bytes: DataView | null | undefined;
  count: number;
  indices: number[];
  // GPU-resident panels: frame -> engine colormap slot, painted with a GPU range
  // through each tile's visible WebGPU canvas; bytes stay the settle/export fallback.
  gpuSlots?: Map<number, number> | null;
  gpuRanges?: Map<number, { min: number; max: number }> | null;
  gpuVersion?: number;
  gpuEngine?: GPUColormapEngine | null;
  labels: string[];
  sourceIds?: string[];
  activeIdx: number;
  shapeRows: number;
  shapeCols: number;
  cols: number;
  colormap: string;
  scaleMode: "linear" | "log";
  vminPct: number;
  vmaxPct: number;
  /** Contrast between two percentiles of each image, or null for the handles' range. */
  percentiles: Percentiles | null;
  absoluteMin?: number | null;
  absoluteMax?: number | null;
  smooth: boolean;
  cursorRow: number;
  cursorCol: number;
  status: string;
  themeColors: ReturnType<typeof useTheme>["colors"];
  panelChromeVisible: boolean;
  showScaleBar: boolean;
  pixelSize: number;
  pixelUnit: string;
  panelOrder: number[];
  hidden: number[];
  starred: number[];
  reorderMode: boolean;
  draggingFrame: number | null;
  pendingMoveFrame: number | null;
  maxWidthPx: number;
  preferredPanelWidthPx?: number;
  panelGapPx: number;
  onResizeStart?: (event: React.PointerEvent<HTMLElement>, panelScale?: number) => void;
  onSelect: (idx: number) => void;
  onToggleStar: (idx: number) => void;
  onHide: (idx: number) => void;
  onReorderFrame: (dragFrame: number, targetFrame: number) => void;
  onDragFrameChange: (idx: number | null) => void;
  onPendingMoveFrameChange: (idx: number | null) => void;
  onPositionChange?: (row: number, col: number, commit?: boolean) => void;
  onGpuRendererReady?: (requestRender: (() => void) | null) => void;
}

const CompareVirtualGrid = React.memo(function CompareVirtualGrid({
  kind = "virtual",
  scanRegion,
  bytes,
  count,
  indices,
  gpuSlots,
  gpuRanges,
  gpuVersion,
  gpuEngine,
  labels,
  sourceIds = [],
  activeIdx,
  shapeRows,
  shapeCols,
  cols,
  colormap,
  scaleMode,
  vminPct,
  vmaxPct,
  percentiles,
  absoluteMin,
  absoluteMax,
  smooth,
  cursorRow,
  cursorCol,
  status,
  themeColors,
  panelChromeVisible,
  showScaleBar,
  pixelSize,
  pixelUnit,
  panelOrder,
  hidden,
  starred,
  reorderMode,
  draggingFrame,
  pendingMoveFrame,
  maxWidthPx,
  preferredPanelWidthPx = 0,
  panelGapPx,
  onResizeStart,
  onSelect,
  onToggleStar,
  onHide,
  onReorderFrame,
  onDragFrameChange,
  onPendingMoveFrameChange,
  onPositionChange,
  onGpuRendererReady,
  residentCountView,
  gpuBytesCurrent = false,
  sourceLoading = false,
}: CompareVirtualGridProps) {
  const canUpdatePosition = Boolean(onPositionChange);
  const autoContrast = percentiles !== null;
  const percentileLow = percentiles ? percentiles[0] : 1;
  const percentileHigh = percentiles ? percentiles[1] : 99;
  const panDragRef = React.useRef<{ clientX: number; clientY: number; panX: number; panY: number } | null>(null);
  const batchModel = useModel();
  const canvasRefs = React.useRef<(HTMLCanvasElement | null)[]>([]);
  const gpuCanvasRefs = React.useRef<(HTMLCanvasElement | null)[]>([]);
  const gpuContextsRef = React.useRef(new Map<HTMLCanvasElement, {
    engine: GPUColormapEngine; context: GPUCanvasContext;
  }>());
  React.useEffect(() => () => {
    for (const {context} of gpuContextsRef.current.values()) {
      try { context.unconfigure(); } catch {}
    }
    gpuContextsRef.current.clear();
  }, []);
  const canvasDrawCacheRef = React.useRef(new Map<number, {
    canvas: HTMLCanvasElement;
    panel: Float32Array;
    styleKey: string;
  }>());
  const overlayRefs = React.useRef<(HTMLCanvasElement | null)[]>([]);
  const gridRef = React.useRef<HTMLDivElement>(null);
  const tileRefs = React.useRef<(HTMLDivElement | null)[]>([]);
  const isDraggingPositionRef = React.useRef(false);
  const positionDragKeyRef = React.useRef<string | number | null>(null);
  const [isDraggingPosition, setIsDraggingPosition] = React.useState(false);
  const [overlayVersion, setOverlayVersion] = React.useState(0);
  const [compareZoom, setCompareZoom] = React.useState(1);
  const [comparePanX, setComparePanX] = React.useState(0);
  const [comparePanY, setComparePanY] = React.useState(0);
  const compareViewRef = React.useRef({ zoom: 1, panX: 0, panY: 0, raf: 0 });
  const panelPixels = Math.max(1, shapeRows * shapeCols);
  const dpr = useDevicePixelRatio();

  const panels = React.useMemo(() => {
    if (!bytes || count <= 0 || bytes.byteLength < panelPixels * count * 4) {
      return [] as Float32Array[];
    }
    const raw = new Float32Array(bytes.buffer, bytes.byteOffset, panelPixels * count);
    return Array.from({ length: count }, (_, idx) => {
      const start = idx * panelPixels;
      return raw.subarray(start, start + panelPixels);
    });
  }, [bytes, count, panelPixels]);
  const sourceIndices = indices || [];
  const [previewIndices, setPreviewIndices] = React.useState<number[] | null>(null);
  const panelByFrame = React.useMemo(() => {
    const byFrame = new Map<number, Float32Array>();
    (indices || []).forEach((frame, index) => {
      const panel = panels[index];
      if (panel) byFrame.set(frame, panel);
    });
    return byFrame;
  }, [indices, panels]);
  const displayIndices = React.useMemo(() => {
    const available = new Set(sourceIndices);
    const hiddenSet = new Set((hidden || []).filter((idx) => Number.isInteger(idx) && available.has(idx)));
    const ordered: number[] = [];
    const seen = new Set<number>();
    (panelOrder || []).forEach((idx) => {
      if (available.has(idx) && !hiddenSet.has(idx) && !seen.has(idx)) {
        ordered.push(idx);
        seen.add(idx);
      }
    });
    sourceIndices.forEach((idx) => {
      if (!hiddenSet.has(idx) && !seen.has(idx)) ordered.push(idx);
    });
    return ordered;
  }, [hidden, panelOrder, sourceIndices]);
  const orderKey = displayIndices.join("|");

  React.useEffect(() => {
    setPreviewIndices(null);
  }, [orderKey, reorderMode]);

  const renderIndices = (
    reorderMode && previewIndices && previewIndices.length === displayIndices.length
      ? previewIndices
      : displayIndices
  );
  const renderEntries = React.useMemo(() => {
    return (renderIndices || [])
      .map((frame) => ({
        frame,
        panel: panelByFrame.get(frame),
        gpuLoaded: Boolean(gpuSlots?.has(frame) && gpuEngine && (gpuBytesCurrent || gpuRanges?.has(frame))),
      }))
      .filter((entry) => sourceLoading || entry.panel !== undefined || entry.gpuLoaded);
  }, [gpuBytesCurrent, gpuEngine, gpuRanges, gpuSlots, gpuVersion, panelByFrame, renderIndices, sourceLoading]);

  const renderGpuSlotsNow = React.useCallback((): number => {
    if (!gpuEngine || !gpuSlots) return 0;
    const liveRange = gpuBytesCurrent && !autoContrast && !(absoluteMin != null && absoluteMax != null);
    const lut = COLORMAPS[colormap] || COLORMAPS.inferno;
    gpuEngine.uploadLUT(colormap, lut);
    const panels: {
      canvas: HTMLCanvasElement;
      range: { vmin: number; vmax: number };
      slot: number;
    }[] = [];
    renderEntries.forEach((entry, localIdx) => {
      const slot = gpuSlots.get(entry.frame);
      const rawRange = gpuRanges?.get(entry.frame) ?? (gpuBytesCurrent ? {min: 0, max: 1} : undefined);
      const canvas = gpuCanvasRefs.current[localIdx];
      if (slot === undefined || !rawRange || !canvas) return;
      const transformRangeValue = (value: number) => scaleMode === "log" ? displayLog(value) : value;
      const rangeMin = transformRangeValue(rawRange.min);
      const rangeMax = transformRangeValue(rawRange.max);
      const span = Math.max(0, rangeMax - rangeMin);
      const displayRange = absoluteMin != null && absoluteMax != null
        ? {vmin: transformRangeValue(absoluteMin), vmax: transformRangeValue(absoluteMax)}
        : autoContrast && entry.panel
          ? percentileClip(scaleMode === "log" ? displayLogScale(entry.panel) : entry.panel, percentileLow, percentileHigh)
        : {
          vmin: rangeMin + span * Math.max(0, Math.min(100, vminPct)) / 100,
          vmax: rangeMin + span * Math.max(0, Math.min(100, vmaxPct)) / 100,
        };
      panels.push({ canvas, range: displayRange, slot });
    });
    if (!panels.length) return 0;
    // Keep each display context attached to its visible canvas. Snapshotting
    // an offscreen presentation texture can return black after compositing.
    for (const [canvas, target] of gpuContextsRef.current) {
      if (!canvas.isConnected || target.engine !== gpuEngine) {
        try { target.context.unconfigure(); } catch {}
        gpuContextsRef.current.delete(canvas);
      }
    }
    const contexts: GPUCanvasContext[] = [];
    const slots: number[] = [];
    for (const panel of panels) {
      let target = gpuContextsRef.current.get(panel.canvas);
      if (!target || panel.canvas.width !== shapeCols || panel.canvas.height !== shapeRows) {
        try { target?.context.unconfigure(); } catch {}
        const context = gpuEngine.configureCanvas(panel.canvas, shapeCols, shapeRows);
        if (!context) continue;
        target = {engine: gpuEngine, context};
        gpuContextsRef.current.set(panel.canvas, target);
      }
      if (liveRange) {
        contexts.push(target.context);
        slots.push(panel.slot);
        continue;
      }
      gpuEngine.renderPanelSlotsDirectToCanvas(
        [panel.slot], panel.range, scaleMode === "log", target.context,
        {width: shapeCols, height: shapeRows, panelCount: 1, cols: 1, rows: 1,
          gap: 0, bgRgb: 0, transforms: [{zoom: 1, panX: 0, panY: 0}], smooth},
      );
    }
    if (liveRange) {
      // Reduce the current images and color them in one submission. A dark-
      // field drag must not display new counts through the old bright range.
      return gpuEngine.renderSlotsDirectWithGpuRangeToCanvases(
        slots, contexts, vminPct, vmaxPct, scaleMode === "log",
        {width: shapeCols, height: shapeRows, bgRgb: 0, smooth},
      );
    }
    return panels.length;
  }, [absoluteMin, absoluteMax, autoContrast, colormap, gpuBytesCurrent, gpuEngine, gpuRanges, gpuSlots, percentileHigh, percentileLow, renderEntries, scaleMode, shapeCols, shapeRows, smooth, vmaxPct, vminPct]);

  const gpuRenderRef = React.useRef(renderGpuSlotsNow);
  gpuRenderRef.current = renderGpuSlotsNow;
  const gpuRenderRafRef = React.useRef(0);
  const requestGpuRender = React.useCallback(() => {
    if (gpuRenderRafRef.current) return;
    gpuRenderRafRef.current = requestAnimationFrame(() => {
      gpuRenderRafRef.current = 0;
      gpuRenderRef.current();
    });
  }, []);
  React.useEffect(() => () => cancelAnimationFrame(gpuRenderRafRef.current), []);

  React.useEffect(() => {
    onGpuRendererReady?.(requestGpuRender);
    return () => onGpuRendererReady?.(null);
  }, [onGpuRendererReady, requestGpuRender]);

  React.useEffect(() => {
    // New host bytes are not a new GPU image until the uploader advances the
    // version. Redrawing for the bytes as well would present the old slots.
    requestGpuRender();
  }, [gpuVersion, requestGpuRender, absoluteMin, absoluteMax, autoContrast, percentileHigh, percentileLow,
    colormap, gpuEngine, gpuRanges, gpuSlots, orderKey, previewIndices,
    scaleMode, shapeCols, shapeRows, smooth, vmaxPct, vminPct]);

  const movePreviewFrame = React.useCallback((dragFrame: number, targetFrame: number) => {
    if (dragFrame === targetFrame) return;
    setPreviewIndices((current) => {
      const base = current && current.length === displayIndices.length ? current : [...displayIndices];
      if (!base.includes(dragFrame) || !base.includes(targetFrame)) return base;
      const next = base.filter((frame) => frame !== dragFrame);
      const targetPos = next.indexOf(targetFrame);
      next.splice(targetPos < 0 ? next.length : targetPos, 0, dragFrame);
      return next;
    });
  }, [displayIndices]);

  React.useEffect(() => {
    const lut = COLORMAPS[colormap] || COLORMAPS.inferno;
    if (gpuEngine) gpuEngine.uploadLUT(colormap, lut);
    const styleKey = [
      colormap,
      scaleMode,
      vminPct,
      vmaxPct,
      autoContrast ? `${percentileLow}-${percentileHigh}` : 0,
      absoluteMin,
      absoluteMax,
      smooth ? 1 : 0,
      shapeRows,
      shapeCols,
    ].join("|");
    const visibleFrames = new Set(renderEntries.map(({ frame }) => frame));
    canvasDrawCacheRef.current.forEach((_, frame) => {
      if (!visibleFrames.has(frame)) canvasDrawCacheRef.current.delete(frame);
    });
    renderEntries.forEach(({ frame, panel }, idx) => {
      const canvas = canvasRefs.current[idx];
      if (!canvas) return;
      const resized = canvas.width !== shapeCols || canvas.height !== shapeRows;
      if (canvas.width !== shapeCols) canvas.width = shapeCols;
      if (canvas.height !== shapeRows) canvas.height = shapeRows;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      // GPU-resident path: adopted slot -> visible WebGPU canvas. This mirrors
      // the single-panel VI path and avoids readback or CPU colormap work.
      const gpuSlot = gpuEngine && gpuSlots ? gpuSlots.get(frame) : undefined;
      if (gpuSlot !== undefined && gpuEngine) {
        canvasDrawCacheRef.current.delete(frame);
        return;
      }
      if (!panel) {
        ctx.clearRect(0, 0, shapeCols, shapeRows);
        canvasDrawCacheRef.current.delete(frame);
        return;
      }
      const previous = canvasDrawCacheRef.current.get(frame);
      if (!resized && previous?.canvas === canvas && previous.panel === panel && previous.styleKey === styleKey) return;
      ctx.imageSmoothingEnabled = smooth;
      if (smooth) ctx.imageSmoothingQuality = "high";

      const scaled = scaleMode === "log" ? displayLogScale(panel) : panel;
      const { min, max } = findDataRange(scaled);
      let vmin: number;
      let vmax: number;
      if (absoluteMin != null && absoluteMax != null) {
        vmin = scaleMode === "log" ? displayLog(absoluteMin) : absoluteMin;
        vmax = scaleMode === "log" ? displayLog(absoluteMax) : absoluteMax;
      } else if (autoContrast) {
        ({ vmin, vmax } = percentileClip(scaled, percentileLow, percentileHigh));
      } else {
        ({ vmin, vmax } = sliderRange(min, max, vminPct, vmaxPct));
      }
      const imageData = ctx.createImageData(shapeCols, shapeRows);
      applyColormap(scaled, imageData.data, lut, vmin, vmax);
      ctx.putImageData(imageData, 0, 0);
      canvasDrawCacheRef.current.set(frame, { canvas, panel, styleKey });
    });
  }, [absoluteMin, absoluteMax, autoContrast, colormap, gpuEngine, gpuSlots, gpuVersion, percentileHigh, percentileLow, renderEntries, scaleMode, shapeCols, shapeRows, smooth, vmaxPct, vminPct]);

  const displayCount = Math.max(1, renderEntries.length);
  const autoCols = preferredPanelWidthPx > 0
    ? Math.max(1, Math.floor(maxWidthPx / preferredPanelWidthPx))
    : displayCount >= 8 ? 4 : displayCount >= 5 ? 3 : displayCount >= 2 ? 2 : 1;
  const requestedMaxCols = cols > 0 ? Math.max(1, Math.floor(cols)) : autoCols;
  const gridCols = Math.max(1, Math.min(displayCount, requestedMaxCols));
  const mobileGridCols = Math.max(1, Math.min(gridCols, 2));
  const gridGapPx = Math.max(0, Math.floor(Number.isFinite(panelGapPx) ? panelGapPx : 0));
  const gridWidth = preferredPanelWidthPx > 0 && cols <= 0
    ? Math.min(maxWidthPx, gridCols * preferredPanelWidthPx + (gridCols - 1) * gridGapPx)
    : maxWidthPx;

  const resizeGripSx = React.useMemo(() => ({
    position: "absolute",
    bottom: 0,
    right: 0,
    width: 16,
    height: 16,
    cursor: "nwse-resize",
    opacity: 0.6,
    pointerEvents: "auto",
    background: `linear-gradient(135deg, transparent 50%, ${themeColors.accent} 50%)`,
    touchAction: "none",
    zIndex: 5,
    "&:hover": { opacity: 1 },
  }), [themeColors.accent]);
  const imageLeft = `${(comparePanX / Math.max(1, shapeCols)) * 100}%`;
  const imageTop = `${(comparePanY / Math.max(1, shapeRows)) * 100}%`;
  const imageWidth = `${compareZoom * 100}%`;
  const imageHeight = `${compareZoom * 100}%`;
  React.useEffect(() => {
    const view = compareViewRef.current;
    view.zoom = compareZoom;
    view.panX = comparePanX;
    view.panY = comparePanY;
  }, [compareZoom, comparePanX, comparePanY]);

  // Identity view for a new image shape, a double-click and the Reset button.
  const resetCompareView = React.useCallback(() => {
    const view = compareViewRef.current;
    view.zoom = 1;
    view.panX = 0;
    view.panY = 0;
    setCompareZoom(1);
    setComparePanX(0);
    setComparePanY(0);
  }, []);

  React.useEffect(() => {
    resetCompareView();
  }, [shapeCols, shapeRows]);

  React.useEffect(() => {
    return () => {
      const raf = compareViewRef.current.raf;
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  const zoomCompareAt = React.useCallback((tile: HTMLDivElement, clientX: number, clientY: number, deltaY: number) => {
    const rect = tile.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const mouseX = ((clientX - rect.left) / rect.width) * shapeCols;
    const mouseY = ((clientY - rect.top) / rect.height) * shapeRows;
    const view = compareViewRef.current;
    const zoomFactor = deltaY > 0 ? 0.9 : 1.1;
    const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, view.zoom * zoomFactor));
    const zoomRatio = newZoom / view.zoom;
    view.zoom = newZoom;
    view.panX = mouseX - (mouseX - view.panX) * zoomRatio;
    view.panY = mouseY - (mouseY - view.panY) * zoomRatio;
    if (view.raf === 0) {
      view.raf = requestAnimationFrame(() => {
        view.raf = 0;
        setCompareZoom(view.zoom);
        setComparePanX(view.panX);
        setComparePanY(view.panY);
      });
    }
  }, [shapeCols, shapeRows]);

  // Rolling streams replace tile nodes even when their frame indices and count stay the same.
  const hasTiles = renderEntries.length > 0;
  React.useEffect(() => {
    const grid = gridRef.current;
    if (!grid) return;
    const onWheel = (event: WheelEvent) => {
      const tile = event.target instanceof Element
        ? event.target.closest<HTMLDivElement>("[data-comparison-zoom]") : null;
      if (!tile || !event.deltaY) return;
      event.preventDefault();
      event.stopPropagation();
      zoomCompareAt(tile, event.clientX, event.clientY, event.deltaY);
    };
    grid.addEventListener("wheel", onWheel, { passive: false });
    return () => grid.removeEventListener("wheel", onWheel);
  }, [hasTiles, zoomCompareAt]);

  const handleCompareDoubleClick = React.useCallback((event: React.MouseEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    resetCompareView();
  }, [resetCompareView]);

  const updatePositionFromPointer = React.useCallback((
    tile: HTMLDivElement,
    clientX: number,
    clientY: number,
    commit = false,
  ) => {
    const rect = tile.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const tileX = ((clientX - rect.left) / rect.width) * shapeCols;
    const tileY = ((clientY - rect.top) / rect.height) * shapeRows;
    const col = Math.round(Math.max(0, Math.min(shapeCols - 1, canvasToMask(tileX, compareZoom, comparePanX))));
    const row = Math.round(Math.max(0, Math.min(shapeRows - 1, canvasToMask(tileY, compareZoom, comparePanY))));
    // The parent coalesces scan/detector requests once per animation frame.
    // A second rAF here adds a full display frame to every pointer move.
    onPositionChange?.(row, col, commit);
  }, [comparePanX, comparePanY, compareZoom, onPositionChange, shapeCols, shapeRows]);

  React.useLayoutEffect(() => {
    const bump = () => setOverlayVersion((value) => value + 1);
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(bump) : null;
    tileRefs.current.forEach((node) => {
      if (node) observer?.observe(node);
    });
    bump();
    return () => observer?.disconnect();
  }, [gridCols, mobileGridCols, renderEntries.length]);

  React.useEffect(() => {
    let raf = 0;
    const paint = () => {
    raf = 0;
    renderEntries.forEach(({ panel, gpuLoaded }, idx) => {
      const overlay = overlayRefs.current[idx];
      const tile = tileRefs.current[idx];
      if (!overlay || !tile) return;
      const cssWidth = Math.max(1, Math.round(tile.clientWidth));
      const cssHeight = Math.max(1, Math.round(tile.clientHeight));
      const width = Math.max(1, Math.round(cssWidth * dpr));
      const height = Math.max(1, Math.round(cssHeight * dpr));
      if (overlay.width !== width) overlay.width = width;
      if (overlay.height !== height) overlay.height = height;
      const ctx = overlay.getContext("2d");
      ctx?.clearRect(0, 0, overlay.width, overlay.height);
      if (!panel && !gpuLoaded) return;
      if (showScaleBar && cssWidth >= 96) drawScaleBarHiDPI(overlay, dpr, compareZoom, pixelSize || 1, pixelUnit, shapeCols);
      if (!canUpdatePosition) return;
      // A scan ROI replaces the scan-position crosshair, as on the single image.
      if (scanRegion && scanRegion.mode !== "off") {
        drawViRoiOverlayHiDPI(overlay, dpr, scanRegion.mode,
          scanRegion.row, scanRegion.col, scanRegion.radius, scanRegion.width, scanRegion.height,
          compareZoom, comparePanX, comparePanY, shapeCols, shapeRows, isDraggingPosition, false, false);
      } else {
        drawViPositionMarker(
          overlay,
          dpr,
          cursorRow,
          cursorCol,
          compareZoom,
          comparePanX,
          comparePanY,
          shapeCols,
          shapeRows,
          isDraggingPosition,
          idx === 0 && cssWidth >= 96,
        );
      }
    });
    };
    const changed = () => { if (!raf) raf = requestAnimationFrame(paint); };
    paint();
    batchModel.on("change:pos_row", changed); batchModel.on("change:pos_col", changed);
    return () => { if (raf) cancelAnimationFrame(raf); batchModel.off("change:pos_row", changed); batchModel.off("change:pos_col", changed); };
  }, [batchModel, kind, comparePanX, comparePanY, compareZoom, cursorCol, cursorRow, dpr, isDraggingPosition, overlayVersion, pixelSize, pixelUnit, renderEntries, shapeCols, shapeRows, showScaleBar, scanRegion, canUpdatePosition]);

  // Hover readout: the value under the pointer, read from the panel's bytes or,
  // for a GPU-only panel, four bytes of its resident counts.
  const readoutRefs = React.useRef<(HTMLSpanElement | null)[]>([]);
  const hoverReaderRef = React.useRef<ReturnType<typeof createResidentHoverReader> | null>(null);
  React.useEffect(() => {
    hoverReaderRef.current = createResidentHoverReader();
    return () => { hoverReaderRef.current?.dispose(); hoverReaderRef.current = null; };
  }, []);
  React.useEffect(() => {
    hoverReaderRef.current?.clear();
    readoutRefs.current.forEach(node => { if (node) node.style.opacity = "0"; });
  }, [gpuVersion, bytes]);
  const updateReadout = React.useCallback((localIdx: number, frame: number, gpuLoaded: boolean, tile: HTMLDivElement, clientX: number, clientY: number) => {
    const node = readoutRefs.current[localIdx];
    const rect = tile.getBoundingClientRect();
    if (!node || rect.width <= 0 || rect.height <= 0) return;
    const col = Math.round(canvasToMask(((clientX - rect.left) / rect.width) * shapeCols, compareZoom, comparePanX));
    const row = Math.round(canvasToMask(((clientY - rect.top) / rect.height) * shapeRows, compareZoom, comparePanY));
    hoverReaderRef.current?.clear();
    node.style.opacity = "0";
    if (row < 0 || row >= shapeRows || col < 0 || col >= shapeCols) return;
    const show = (text: string) => { node.textContent = `(${row}, ${col}) ${text}`; node.style.opacity = "1"; };
    // A GPU tile is drawn over the bytes, which may be from another source.
    const panel = panelByFrame.get(frame);
    const resident = gpuLoaded ? residentCountView?.(frame) : null;
    if (resident) hoverReaderRef.current?.request(resident.view, row * shapeCols + col, resident.isCurrent, count => show(String(count)));
    else if ((!gpuLoaded || gpuBytesCurrent) && panel) show(formatNumber(panel[row * shapeCols + col]));
  }, [comparePanX, comparePanY, compareZoom, gpuBytesCurrent, panelByFrame, residentCountView, shapeCols, shapeRows]);
  const hideReadout = React.useCallback((localIdx: number) => {
    hoverReaderRef.current?.clear();
    const node = readoutRefs.current[localIdx];
    if (node) node.style.opacity = "0";
  }, []);
  React.useEffect(() => {
    const key = positionDragKeyRef.current;
    if (key === null || renderEntries.some(({frame}) => comparisonPanelKey(frame, sourceIds) === key)) return;
    // An evicted scan ends its gesture; it must not continue on a reused slot.
    positionDragKeyRef.current = null;
    panDragRef.current = null;
    isDraggingPositionRef.current = false;
    setIsDraggingPosition(false);
  }, [renderEntries, sourceIds]);
  const panelTiles = React.useMemo(() => renderEntries.map(({ frame, panel, gpuLoaded }, localIdx) => {
          const loaded = gpuLoaded || panel !== undefined;
          // Tests and screenshot tools read the canvas on screen: the WebGPU tile
          // covers the bytes canvas whenever the panel is resident.
          const outputName = kind === "diffraction" ? "show4dstem-comparison-diffraction" : `show4dstem-compare-${frame}`;
          const active = frame === activeIdx;
          const label = labels && labels.length > frame ? labels[frame] : `Dataset ${frame + 1}`;
          const isStarred = (starred || []).includes(frame);
          const isDragging = draggingFrame === frame;
          const isPendingMove = pendingMoveFrame === frame;
          // A release (or a cancelled pointer) ends a pan, or commits the dragged position.
          const finishPointer = (event: React.PointerEvent<HTMLDivElement>) => {
            positionDragKeyRef.current = null;
            if (panDragRef.current) {
              panDragRef.current = null;
              return;
            }
            if (!isDraggingPositionRef.current) return;
            updatePositionFromPointer(event.currentTarget, event.clientX, event.clientY, true);
            isDraggingPositionRef.current = false;
            setIsDraggingPosition(false);
          };
          const tileRing = isPendingMove
            ? "inset 0 0 0 2px #facc15, inset 0 0 0 3px rgba(0,0,0,0.75)"
            : active
              ? `inset 0 0 0 2px ${themeColors.accent}, inset 0 0 0 3px rgba(255,255,255,0.72)`
              : "none";
          return (
            <Box
              key={comparisonPanelKey(frame, sourceIds)}
              ref={(node: HTMLDivElement | null) => { tileRefs.current[localIdx] = node; }}
              role="button"
              aria-label={`Show4DSTEM ${kind === "diffraction" ? "diffraction" : "multiple"} panel ${frame + 1}`}
              data-comparison-zoom={compareZoom}
              data-comparison-pan={`${comparePanX},${comparePanY}`}
              tabIndex={0}
              draggable={reorderMode}
              onDoubleClick={handleCompareDoubleClick}
              onPointerDown={(event) => {
                const target = event.target instanceof Element ? event.target : null;
                if (!loaded || reorderMode || target?.closest("button") || (!canUpdatePosition && !event.shiftKey)) return;
                positionDragKeyRef.current = comparisonPanelKey(frame, sourceIds);
                event.currentTarget.setPointerCapture(event.pointerId);
                if (event.shiftKey) {
                  panDragRef.current = { clientX: event.clientX, clientY: event.clientY, panX: comparePanX, panY: comparePanY };
                  return;
                }
                isDraggingPositionRef.current = true;
                setIsDraggingPosition(true);
                onSelect(frame);
                updatePositionFromPointer(event.currentTarget, event.clientX, event.clientY);
              }}
              onPointerMove={(event) => {
                if (kind !== "diffraction") updateReadout(localIdx, frame, gpuLoaded, event.currentTarget, event.clientX, event.clientY);
                const pan = panDragRef.current;
                if (pan) {
                  event.preventDefault();
                  const rect = event.currentTarget.getBoundingClientRect();
                  const view = compareViewRef.current;
                  view.panX = pan.panX + (event.clientX - pan.clientX) * shapeCols / rect.width;
                  view.panY = pan.panY + (event.clientY - pan.clientY) * shapeRows / rect.height;
                  if (!view.raf) {
                    view.raf = requestAnimationFrame(() => {
                      view.raf = 0;
                      setComparePanX(view.panX);
                      setComparePanY(view.panY);
                    });
                  }
                  return;
                }
                if (!isDraggingPositionRef.current || reorderMode) return;
                event.preventDefault();
                updatePositionFromPointer(event.currentTarget, event.clientX, event.clientY);
              }}
              onPointerLeave={() => hideReadout(localIdx)}
              onPointerUp={finishPointer}
              onPointerCancel={finishPointer}
              onLostPointerCapture={() => {
                positionDragKeyRef.current = null;
                panDragRef.current = null;
                isDraggingPositionRef.current = false;
                setIsDraggingPosition(false);
              }}
              onClick={() => {
                if (!reorderMode) {
                  onSelect(frame);
                  return;
                }
                if (pendingMoveFrame == null) {
                  onPendingMoveFrameChange(frame);
                  return;
                }
                if (pendingMoveFrame === frame) {
                  onPendingMoveFrameChange(null);
                  return;
                }
                onReorderFrame(pendingMoveFrame, frame);
                onPendingMoveFrameChange(null);
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  if (reorderMode) {
                    if (pendingMoveFrame == null) {
                      onPendingMoveFrameChange(frame);
                    } else if (pendingMoveFrame === frame) {
                      onPendingMoveFrameChange(null);
                    } else {
                      onReorderFrame(pendingMoveFrame, frame);
                      onPendingMoveFrameChange(null);
                    }
                  } else {
                    onSelect(frame);
                  }
                }
              }}
              onDragStart={(event) => {
                if (!reorderMode) return;
                event.dataTransfer.effectAllowed = "move";
                event.dataTransfer.setData("text/plain", String(frame));
                setPreviewIndices([...displayIndices]);
                onDragFrameChange(frame);
              }}
              onDragEnter={(event) => {
                if (!reorderMode || draggingFrame == null || draggingFrame === frame) return;
                event.preventDefault();
                movePreviewFrame(draggingFrame, frame);
              }}
              onDragOver={(event) => {
                if (!reorderMode) return;
                event.preventDefault();
                event.dataTransfer.dropEffect = "move";
              }}
              onDrop={(event) => {
                if (!reorderMode) return;
                event.preventDefault();
                const rawFrame = event.dataTransfer.getData("text/plain");
                const dragFrame = rawFrame ? Number(rawFrame) : draggingFrame;
                if (typeof dragFrame === "number" && Number.isInteger(dragFrame) && dragFrame !== frame) {
                  onReorderFrame(dragFrame, frame);
                }
                setPreviewIndices(null);
                onDragFrameChange(null);
                onPendingMoveFrameChange(null);
              }}
              onDragEnd={() => {
                setPreviewIndices(null);
                onDragFrameChange(null);
              }}
              sx={{
                position: "relative",
                bgcolor: "#000",
                containerType: "inline-size",
                border: "none",
                boxSizing: "border-box",
                outline: "none",
                cursor: reorderMode ? "grab" : canUpdatePosition ? "crosshair" : "default",
                overflow: "hidden",
                touchAction: reorderMode ? "auto" : "none",
                opacity: isDragging ? 0.45 : 1,
                transform: isPendingMove ? "translateY(-2px)" : "translateY(0)",
                transition: "transform 120ms ease, opacity 120ms ease",
                aspectRatio: `${shapeCols} / ${shapeRows}`,
                "&::after": {
                  content: '""',
                  position: "absolute",
                  inset: 0,
                  pointerEvents: "none",
                  boxShadow: tileRing,
                  transition: "box-shadow 120ms ease",
                  zIndex: 4,
                },
                "&:focus-visible::after": {
                  boxShadow: `inset 0 0 0 2px ${themeColors.accent}, inset 0 0 0 4px rgba(255,255,255,0.82)`,
                },
                "&:hover .show4dstem-compare-hide-button, &:focus-within .show4dstem-compare-hide-button": {
                  opacity: 1,
                  pointerEvents: "auto",
                  transform: "translateY(0)",
                },
                "&:hover .show4dstem-compare-star-button, &:focus-within .show4dstem-compare-star-button": {
                  opacity: 1,
                  pointerEvents: "auto",
                  transform: "translateY(0)",
                },
                "@media (hover: none), (pointer: coarse)": {
                  "& .show4dstem-compare-hide-button": { display: "none" },
                  "& .show4dstem-compare-star-button": { opacity: 1, pointerEvents: "auto", transform: "translateY(0)" },
                },
                ...(reorderMode ? {
                  "@keyframes show4dstem-compare-reorder-jiggle": {
                    "0%": { rotate: "-0.25deg" },
                    "100%": { rotate: "0.25deg" },
                  },
                  animation: "show4dstem-compare-reorder-jiggle 180ms ease-in-out infinite alternate",
                } : {}),
              }}
            >
              {!loaded && (
                <Box data-show4dstem-panel-loading="true" sx={{
                  position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center",
                  bgcolor: themeColors.bgAlt, color: themeColors.textMuted, fontFamily: SHOW4DSTEM_UI_FONT, fontSize: 11, pointerEvents: "none",
                }}>
                  Loading
                </Box>
              )}
              <span
                ref={node => { readoutRefs.current[localIdx] = node; }}
                data-show4dstem-panel-readout={frame}
                style={{ position: "absolute", left: 4, bottom: 4, zIndex: 5, pointerEvents: "none", opacity: 0,
                  color: "white", background: "rgba(0,0,0,0.6)", fontSize: 11, padding: "1px 3px", fontVariantNumeric: "tabular-nums" }}
              />
              <canvas
                data-quantem-scientific-output={gpuLoaded ? undefined : outputName}
                ref={(node) => { canvasRefs.current[localIdx] = node; }}
                width={shapeCols}
                height={shapeRows}
                style={{
                  position: "absolute",
                  left: imageLeft,
                  top: imageTop,
                  width: imageWidth,
                  height: imageHeight,
                  imageRendering: smooth ? "auto" : "pixelated",
                  pointerEvents: "none",
                }}
              />
              <canvas
                data-quantem-scientific-output={gpuLoaded ? outputName : undefined}
                ref={(node) => { gpuCanvasRefs.current[localIdx] = node; }}
                width={shapeCols}
                height={shapeRows}
                style={{
                  position: "absolute",
                  left: imageLeft,
                  top: imageTop,
                  width: imageWidth,
                  height: imageHeight,
                  imageRendering: smooth ? "auto" : "pixelated",
                  pointerEvents: "none",
                  opacity: gpuLoaded ? 1 : 0,
                  zIndex: 2,
                }}
              />
              <canvas
                ref={(node) => { overlayRefs.current[localIdx] = node; }}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  pointerEvents: "none",
                  zIndex: 2,
                }}
              />
              <Box
                sx={{
                  position: "absolute",
                  top: 6,
                  left: "min(28px, 10%)",
                  right: "min(28px, 10%)",
                  px: 0.5,
                  color: "rgba(255,255,255,0.95)",
                  fontFamily: SHOW4DSTEM_UI_FONT,
                  fontSize: 11,
                  fontWeight: 700,
                  lineHeight: 1.2,
                  textAlign: "center",
                  textShadow: "1px 1px 0 rgba(0,0,0,0.85), 0 0 3px rgba(0,0,0,0.75)",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  pointerEvents: "none",
                  userSelect: "none",
                  zIndex: 2,
                  "& .show4dstem-full-tile-label": { display: "inline" },
                  "& .show4dstem-compact-tile-label": { display: "none" },
                  "@container (max-width: 96px)": {
                    top: 3,
                    fontSize: 9,
                    "& .show4dstem-full-tile-label": { display: "none" },
                    "& .show4dstem-compact-tile-label": { display: "inline" },
                  },
                }}
                title={label}
              >
                <span className="show4dstem-full-tile-label">{label}</span>
                <span className="show4dstem-compact-tile-label">{frame + 1}</span>
              </Box>
              {panelChromeVisible && reorderMode && (
                <Box
                  sx={reorderBadgeSx}
                >
                  <DragIndicatorIcon sx={{ fontSize: 18 }} />
                </Box>
              )}
              {panelChromeVisible && (
                <Tooltip title={(isStarred ? "Unstar " : "Star ") + label}>
                  <IconButton
                    size="small"
                    aria-label={`${isStarred ? "Unstar" : "Star"} Show4DSTEM multiple panel ${frame + 1}`}
                    className="show4dstem-compare-star-button"
                    data-frame={frame}
                    onPointerDown={(event) => event.stopPropagation()}
                    onMouseDown={(event) => event.stopPropagation()}
                    onMouseUp={(event) => event.stopPropagation()}
                    onClick={(event) => {
                      event.stopPropagation();
                      onToggleStar(frame);
                    }}
                    sx={panelStarButtonSx(isStarred)}
                  >
                    {isStarred ? "★" : "☆"}
                  </IconButton>
                </Tooltip>
              )}
              {panelChromeVisible && (
                <Tooltip title={renderEntries.length <= 1 ? "Cannot hide the last visible panel" : `Hide ${label}`}>
                  <IconButton
                    size="small"
                    disabled={renderEntries.length <= 1}
                    aria-label={renderEntries.length <= 1 ? "Cannot hide the last visible panel" : `Hide Show4DSTEM multiple panel ${frame + 1}`}
                    className="show4dstem-compare-hide-button"
                    data-frame={frame}
                    onPointerDown={(event) => event.stopPropagation()}
                    onMouseDown={(event) => event.stopPropagation()}
                    onClick={(event) => {
                      event.stopPropagation();
                      if (renderEntries.length > 1) onHide(frame);
                    }}
                    sx={{
                      position: "absolute",
                      top: 5,
                      left: 5,
                      width: 22,
                      height: 22,
                      p: 0,
                      opacity: 0,
                      transform: "translateY(-3px)",
                      transition: "opacity 120ms ease, transform 120ms ease, background-color 120ms ease, color 120ms ease",
                      color: renderEntries.length <= 1 ? "rgba(255,255,255,0.25)" : "rgba(255,255,255,0.75)",
                      bgcolor: "rgba(0,0,0,0.22)",
                      pointerEvents: "none",
                      zIndex: 3,
                      "&:hover, &:focus-visible": {
                        bgcolor: "rgba(0,0,0,0.42)",
                        color: "rgba(255,255,255,0.95)",
                      },
                    }}
                  >
                    <VisibilityOffIcon sx={{ fontSize: 15 }} />
                  </IconButton>
                </Tooltip>
              )}
              {panelChromeVisible && onResizeStart && !reorderMode && (
                <Box
                  onPointerDown={(event) => {
                    const view = event.currentTarget.ownerDocument.defaultView;
                    const activeGridCols = view && view.innerWidth <= 700 ? mobileGridCols : gridCols;
                    onResizeStart(event, activeGridCols);
                  }}
                  aria-label={`Resize Show4DSTEM multiple panel ${frame + 1}`}
                  role="button"
                  tabIndex={-1}
                  className="show4dstem-compare-panel-resize"
                  title="Resize panels"
                  sx={resizeGripSx}
                />
              )}
            </Box>
          );
        }), [
    renderEntries, activeIdx, labels, sourceIds, starred, draggingFrame,
    pendingMoveFrame, themeColors, reorderMode, handleCompareDoubleClick,
    updatePositionFromPointer, updateReadout, hideReadout, onSelect, canUpdatePosition, onPendingMoveFrameChange, onReorderFrame,
    displayIndices, onDragFrameChange, movePreviewFrame, shapeCols, shapeRows,
    imageLeft, imageTop, imageWidth, imageHeight, smooth, panelChromeVisible,
    onToggleStar, onHide, onResizeStart, mobileGridCols, gridCols, resizeGripSx, kind, compareZoom, comparePanX, comparePanY,
  ]);

  if (renderEntries.length === 0) {
    return (
      <Box sx={{ border: `1px solid ${themeColors.border}`, bgcolor: themeColors.bgAlt, px: 1, py: 2 }}>
        <Typography sx={{ fontSize: 11, color: themeColors.textMuted }}>
          {status || "Multiple grid is waiting for multiple frames or datasets."}
        </Typography>
      </Box>
    );
  }

  return (
    <Box ref={gridRef} title="Scroll to zoom · Shift-drag to pan" sx={{ width: "100%", maxWidth: gridWidth > 0 ? `${gridWidth}px` : "100%", position: "relative", "@media (max-width: 700px)": { maxWidth: "100%" } }}>
      {/* Zoom readout only while zoomed, over the grid: no line of its own. */}
      {Math.abs(compareZoom - 1) > 1e-3 && <Box sx={{ position: "absolute", top: 2, right: 2, zIndex: 3, display: "flex", alignItems: "center", gap: 0.5,
        px: 0.5, borderRadius: "3px", bgcolor: "rgba(0,0,0,0.55)", color: "#fff", fontSize: 10 }}>
        <span>{compareZoom.toFixed(1)}×</span>
        <Button size="small" sx={{ fontSize: 10, minWidth: 0, p: 0, color: "#fff" }} onClick={resetCompareView}>Reset</Button>
      </Box>}
      <Box
        sx={{
          position: "relative",
          display: "grid",
          gridTemplateColumns: `repeat(${gridCols}, minmax(0, 1fr))`,
          gap: `${gridGapPx}px`,
          maxWidth: "100%",
          "@media (max-width: 700px)": {
            gridTemplateColumns: `repeat(${mobileGridCols}, minmax(0, 1fr))`,
            gap: `${gridGapPx}px`,
          },
        }}
      >
        {panelTiles}
      </Box>
    </Box>
  );
});

/** A callback with one identity that always runs the newest ``fn``; for event handlers, never called while rendering. */
function useLatestCallback<A extends unknown[], R>(fn: (...args: A) => R): (...args: A) => R {
  const ref = React.useRef(fn);
  React.useLayoutEffect(() => { ref.current = fn; });
  return React.useCallback((...args: A) => ref.current(...args), []);
}

function useProfileSamples(
  points: { row: number; col: number }[], pixels: DataView | null | undefined,
  rows: number, cols: number, span: number, source: string,
  publish: (data: Float32Array | null) => void,
) {
  const queue = React.useRef<ReturnType<typeof createLatestFrameQueue> | null>(null);
  const sample = useLatestCallback(async (current: () => boolean) => {
    if (points.length !== 2 || pixels?.byteLength !== rows * cols * 4) return;
    const [first, last] = points;
    const data = new Float32Array(pixels.buffer, pixels.byteOffset, rows * cols);
    const result = await sampleLineProfileBrowser(data, cols, rows, first.row, first.col, last.row, last.col, span);
    if (current()) publish(result);
  });
  React.useLayoutEffect(() => {
    const sampler = createLatestFrameQueue(sample, error => console.error("[Show4DSTEM] Line profile failed", error));
    queue.current = sampler;
    return () => { sampler.close(); queue.current = null; };
  }, [sample]);
  React.useLayoutEffect(() => { queue.current?.invalidate(); }, [source, rows, cols]);
  React.useEffect(() => {
    if (points.length === 2 && pixels?.byteLength === rows * cols * 4) {
      queue.current?.request();
    } else {
      queue.current?.invalidate();
      publish(null);
    }
  }, [points, pixels, rows, cols, span, source, publish]);
}

// ============================================================================
// Main Component
// ============================================================================
type LiveDetectorView = {
  scan: string;
  mode: string;
  active: boolean;
  preset?: string;
  centerRow: number;
  centerCol: number;
  radius: number;
  inner: number;
  width: number;
  height: number;
  bfRow: number;
  bfCol: number;
  bfRadius: number;
  samplingMrad: number[];
  samplingInvA: number[];
};

function Show4DSTEM() {
  // Direct model access for batched updates
  const model = useModel();
  const commLive = useModelCommLive(model);
  React.useEffect(() => preserveRestoredWidgetModelsOnSave(model), [model]);

  // ─────────────────────────────────────────────────────────────────────────
  // Model State (synced with Python)
  // ─────────────────────────────────────────────────────────────────────────
  const [liveStream] = useModelState<boolean>("live_phase_stream");
  const [showDirect] = useModelState<boolean>("show_direct");
  const directVisible = showDirect !== false;
  const [requestedViSource, setViSource] = useModelState<string>("vi_source");
  const viSource = requestedViSource === "Direct" && !directVisible ? "roi" : requestedViSource;
  const [hoverSource, setHoverSource] = React.useState<string | null>(null);
  const previewHover = React.useMemo(() => createPreviewHover(setHoverSource), []);
  React.useEffect(() => previewHover.cancel, [previewHover]);
  const requestedHoverProduct = hoverSource && !isHoverPreset(hoverSource)
    && (hoverSource !== "Direct" || directVisible) ? hoverSource : null;
  // The scan arriving. Its pixels never pass through React state: a new pattern or new rows are written into
  // arrays kept here and drawn once per animation frame, and the component renders only when the scan itself
  // changes (its name, size or kind) or, a few times a second, for what reads the image (stats, histogram).
  // Comparing megabytes of pixels in a synced trait and rendering the whole viewer for every one of them kept
  // the page busy for most of every second of a scan.
  const liveRows = React.useMemo(() => createLiveRows(), []);
  // The detector image (BF, ABF, ADF, a dragged area) also comes position by position, about 60 batches a
  // second, as `live_image_positions` messages.
  const liveImagePositions = React.useMemo(() => createLiveImage(), []);
  const [preview, setPreview] = React.useState<LiveInfo | null>(
    () => liveInfo(model.get("live_phase_preview") as LiveFrame | undefined));
  const dismissFrozenLive = React.useCallback(() => {
    const frame = model.get("live_phase_preview") as LiveFrame | undefined;
    if (!frame?.frozen) return;
    model.set("live_phase_preview", {});
    model.save_changes();
  }, [model]);
  const livePatternRef = React.useRef<DataView | null>(null);
  const [livePattern, setLivePattern] = React.useState<DataView | null>(null);
  const [liveImageTick, setLiveImageTick] = React.useState(0);
  const drawLiveImageRef = React.useRef<(() => void) | null>(null);
  const drawLivePatternRef = React.useRef<(() => void) | null>(null);
  const liveImageUnderRef = React.useRef<Float32Array | null>(null);
  React.useEffect(() => {
    let frame = 0, drawnRows = -1, drawnPositions = -1, patternDrawn = true, ticked = 0, settle = 0;
    let lastCompleteGeneration: string | undefined;
    const tick = () => {
      setLivePattern(livePatternRef.current);
      setLiveImageTick(count => count + 1);
    };
    const draw = () => {
      frame = 0;
      if (!patternDrawn) { patternDrawn = true; drawLivePatternRef.current?.(); }
      const rows = liveRows.version(), positions = liveImagePositions.version();
      if (rows !== drawnRows || positions !== drawnPositions) {
        drawnRows = rows;
        drawnPositions = positions;
        drawLiveImageRef.current?.();
      }
      const now = performance.now();
      if (now - ticked >= LIVE_STATE_MS) { ticked = now; tick(); }
    };
    const changed = () => {
      if (!frame) frame = requestAnimationFrame(draw);
      // The last rows of a scan also reach the stats and the histogram.
      window.clearTimeout(settle);
      settle = window.setTimeout(tick, LIVE_STATE_MS + 50);
    };
    const patternBytes = (info: LiveInfo | null, bytes: DataView | undefined) =>
      info && bytes && bytes.byteLength === info.detRows * info.detCols * 4 ? bytes : null;
    const onFrame = () => {
      const next = model.get("live_phase_preview") as LiveFrame | undefined;
      const info = liveInfo(next);
      if (info?.completedGeneration !== lastCompleteGeneration) {
        // Whole phases and the existing stripes are separate sources, even
        // when their scan dimensions and user-selected source are unchanged.
        liveRows.forget("Direct");
        lastCompleteGeneration = info?.completedGeneration;
      }
      if (info) {
        liveRows.writeFrame(next);
        // The frame's own pattern shows until the first of the fast ones is there.
        const fast = patternBytes(info, model.get("live_pattern") as DataView | undefined);
        const pattern = fast ?? patternBytes(info, next?.dp);
        if (pattern && pattern !== livePatternRef.current) { livePatternRef.current = pattern; patternDrawn = false; }
      }
      setPreview(before => sameLiveInfo(before, info) ? before : info);
      changed();
    };
    const onPattern = () => {
      if ((model.get("live_phase_preview") as LiveFrame | undefined)?.frozen) return;
      const pattern = model.get("live_pattern") as DataView | undefined;
      if (!pattern?.byteLength) return;
      livePatternRef.current = pattern;
      patternDrawn = false;
      changed();
    };
    const receive = (content: PositionsMessage | RowsMessage, buffers?: DataView[]) => {
      if (content?.type === "live_image_positions") {
        const message = content as PositionsMessage;
        const values = positionValues(buffers?.[0], message.count);
        const at = message.at ? positionIndices(buffers?.[1], message.count) : null;
        if (values && (!message.at || at)
            && liveImagePositions.write(message, values, () => liveImageUnderRef.current, at)) changed();
      } else if (content?.type === "live_image_rows") {
        const message = content as RowsMessage;
        if (message.com_centering && model.get("live_phase_preview")?.scan !== message.scan) return;
        if (message.completed_direct_generation &&
            message.completed_direct_generation !== model.get("live_phase_preview")?.completed_direct_generation) return;
        if (liveRows.write(message, floatValues(buffers?.[0]))) {
          if (message.completed_direct_generation) setLiveImageTick(count => count + 1);
          changed();
        }
      } else if (content?.type === "live_image_clear") {
        liveRows.clear();
        liveImagePositions.forget();
        liveImageUnderRef.current = null;
        changed();
      }
    };
    onFrame();
    model.on("change:live_phase_preview", onFrame);
    model.on("change:live_pattern", onPattern);
    model.on("msg:custom", receive);
    if (typeof model.get("live_com_subscription") === "string") {
      // A fresh view needs its own raw prefix, even when a stopped scan has
      // not published any new rows since the preceding view closed.
      model.set("live_com_subscription", Math.random().toString(36));
      model.save_changes();
    }
    return () => {
      model.off("change:live_phase_preview", onFrame);
      model.off("change:live_pattern", onPattern);
      model.off("msg:custom", receive);
      if (frame) cancelAnimationFrame(frame);
      window.clearTimeout(settle);
    };
  }, [liveImagePositions, liveRows, model]);
  const liveScan = preview?.scan;
  // Which image shows: the operator's choice when this scan sends it, else the one shown before while it has
  // data, else the detector image. Read again with every tick: rows arrive outside React.
  const liveShownRef = React.useRef<string | null>(null);
  const [liveShown, selectedLiveImage] = React.useMemo(() => {
    if (!preview) return [null, null];
    const sends = (name: string) => {
      if (name === "roi") return true;
      return liveImageAvailable(liveRows.get(name, preview.total, preview.cols), preview);
    };
    const wantsCompletedDirect = viSource === "Direct" && (preview.completedGeneration || preview.waitingForDirectStripes);
    const selected = wantsCompletedDirect && !sends("Direct")
      ? "roi" : liveShownImage(viSource, liveShownRef.current, sends);
    return [requestedHoverProduct && sends(requestedHoverProduct) ? requestedHoverProduct : selected, selected];
  }, [liveImageTick, liveRows, preview, requestedHoverProduct, viSource]);
  liveShownRef.current = selectedLiveImage;
  const liveRowImage = React.useMemo(
    () => preview && liveShown && liveShown !== "roi" ? liveRows.get(liveShown, preview.total, preview.cols) : null,
    [liveImageTick, liveRows, liveShown, preview]);
  // The detector image: the positions as they are summed, else the rows the frame brought.
  const liveDetectorArray = React.useMemo(() => {
    if (!preview) return null;
    const data = liveImagePositions.data();
    const previous = liveImagePositions.scan();
    // While the next Live frame's first positions are in transit, the completed detector
    // image is still the background. A slower row preview can be several rows behind.
    if (data && data.length === preview.total * preview.cols
        && (previous === preview.scan || (isLiveFrame(previous ?? undefined) && isLiveFrame(preview.scan)))) return data;
    return liveRows.get("roi", preview.total, preview.cols)?.grid ?? null;
  }, [liveImagePositions, liveImageTick, liveRows, preview]);
  const liveImagePositionsShown = Boolean(preview && liveShown === "roi" && liveDetectorArray
    && liveDetectorArray === liveImagePositions.data());
  liveImageUnderRef.current = preview
    ? liveRows.get("roi", preview.total, preview.cols)?.grid ?? savedImageUnder(model, preview.total * preview.cols)
    : null;
  // What reads the image on the scan grid (hover, profile, FFT, stats): a new view of the same array with each
  // tick, so they read it again.
  const liveImage = React.useMemo(() => {
    const grid = liveRowImage ? liveRowImage.grid : liveDetectorArray;
    return preview && !preview.diffractionOnly && grid
      ? new DataView(grid.buffer, grid.byteOffset, grid.byteLength) : null;
  }, [liveDetectorArray, liveImageTick, liveRowImage, preview]);
  // The array drawn, which stays the same one while rows are written into it: a draw from React happens when
  // this changes, never because rows arrived.
  const liveDrawn = liveRowImage ? liveRowImage.data : liveDetectorArray;
  // The chosen image is not sent for this scan (a scan without a fit has no Direct phase).
  const liveMissing = preview && liveShown && viSource !== liveShown && viSource !== "roi" && liveShown !== requestedHoverProduct
    && !(viSource === "Direct" && preview.mode === "Direct") ? viSource : null;
  // A scan is arriving: the view shows it, and the controls that choose another scan wait.
  const streaming = liveImage !== null;
  // A remounted view may have the frozen descriptor before the kernel resends its rows.
  const restoringLive = !streaming && Boolean(preview?.frozen && !preview.diffractionOnly);
  const showingLivePreview = streaming || restoringLive;
  // A Direct phase sent k x the scan grid is drawn at full resolution.
  const liveDetail = React.useMemo<UpsampledImage | null>(() => liveRowImage && liveRowImage.factor > 1
    ? { data: liveRowImage.data, factor: liveRowImage.factor, rows: liveRowImage.rows * liveRowImage.factor,
        cols: liveRowImage.cols * liveRowImage.factor }
    : null, [liveRowImage]);
  const [viDetailState] = useModelState<{
    label?: string; frame?: number; factor?: number; rows?: number; cols?: number; image?: DataView;
  }>("vi_detail");
  const [savedShapeRows] = useModelState<number>("shape_rows");
  const [savedShapeCols] = useModelState<number>("shape_cols");
  const [savedDetRows] = useModelState<number>("det_rows");
  const [savedDetCols] = useModelState<number>("det_cols");
  const [savedLiveDetectorView] = useModelState<LiveDetectorView>("live_detector_view");
  const [storedDetectorPreset] = useModelState<string>("_detector_preset_name");
  const liveDetectorView = showingLivePreview && preview && savedLiveDetectorView?.scan === preview.scan
    && (preview.detRows !== savedDetRows || preview.detCols !== savedDetCols)
    ? savedLiveDetectorView : undefined;
  // The Python model owns the retained detector. The incoming scan may draw the
  // same detector at another binning, so gestures are sent in model pixels.
  const detectorScale = showingLivePreview && preview && savedDetRows > 1 && savedDetCols > 1
    && preview.detRows / savedDetRows === preview.detCols / savedDetCols ? preview.detRows / savedDetRows : 1;
  const detectorScaleRef = React.useRef(detectorScale);
  detectorScaleRef.current = detectorScale;

  const [posRow, setPosRow] = useModelState<number>("pos_row");
  const [posCol, setPosCol] = useModelState<number>("pos_col");
  const [storedRoiCenterCol] = useModelState<number>("roi_center_col");
  const [storedRoiCenterRow] = useModelState<number>("roi_center_row");
  const roiCenterCol = liveDetectorView?.centerCol ?? (storedRoiCenterCol + 0.5) * detectorScale - 0.5;
  const roiCenterRow = liveDetectorView?.centerRow ?? (storedRoiCenterRow + 0.5) * detectorScale - 0.5;
  // Calibration under the .qem flat names, each [row, col]; an empty list is an uncalibrated axis pair.
  // The scale bars are horizontal, so they measure the column step, and an uncalibrated axis is drawn in pixels.
  const [savedScanSamplingA] = useModelState<number[]>("scan_sampling_A");
  const scanSamplingA = (showingLivePreview ? preview?.scanSamplingA : undefined) ?? savedScanSamplingA;
  const [storedDetectorSamplingMrad] = useModelState<number[]>("detector_sampling_mrad");
  const [storedDetectorSamplingInvA] = useModelState<number[]>("detector_sampling_inv_A");
  const detectorSamplingMrad = liveDetectorView?.samplingMrad ?? storedDetectorSamplingMrad;
  const detectorSamplingInvA = liveDetectorView?.samplingInvA ?? storedDetectorSamplingInvA;
  const scanCalibrated = scanSamplingA?.length === 2;
  const pixelSize = scanCalibrated ? scanSamplingA[1] : 1;
  const scanUnit = scanCalibrated ? "angstrom" : "px";
  const kCalibrated = detectorSamplingMrad?.length === 2 || detectorSamplingInvA?.length === 2;
  const kPixelSize = detectorSamplingMrad?.length === 2 ? detectorSamplingMrad[1] : detectorSamplingInvA?.length === 2 ? detectorSamplingInvA[1] : 1;
  const kPixelUnit = detectorSamplingMrad?.length === 2 ? "mrad" : detectorSamplingInvA?.length === 2 ? "1/angstrom" : "px";
  const [title] = useModelState<string>("title");
  // Where the dataset being browsed is: its folder on one line, its file on the next (11-18). A scan held
  // only in GPU memory has the folder it will be saved into and "not saved (live)".
  const [sourceFolder] = useModelState<string>("source_folder");
  const [sourceFile] = useModelState<string>("source_file");
  const [sourceSelection] = useModelState<string | null>("source_selection");
  const [previewSource] = useModelState<PreviewSource>("preview_source");
  const [showTitle] = useModelState<boolean>("show_title");

  const shapeRows = showingLivePreview && preview ? preview.total : savedShapeRows;
  const shapeCols = showingLivePreview && preview ? preview.cols : savedShapeCols;
  const detRows = showingLivePreview && preview ? preview.detRows : savedDetRows;
  const detCols = showingLivePreview && preview ? preview.detCols : savedDetCols;
  const [savedFrameBytes] = useModelState<DataView>("frame_bytes");
  // While a scan arrives its newest pattern comes on its own trait, many times a second; the preview's pattern (one
  // per batch of rows) shows until the first of those is there.
  const receivedFrameBytes = showingLivePreview && preview
    ? (livePattern && livePattern.byteLength === preview.detRows * preview.detCols * 4 ? livePattern : undefined)
    : savedFrameBytes;
  const [virtualImageBytes, setVirtualImageBytes] = useModelState<DataView>("virtual_image_bytes");
  const [frontendVirtualImage, setFrontendVirtualImage] = React.useState<{ bytes: DataView; over: DataView | null } | null>(null);
  const [viProductLabels] = useModelState<string[]>("vi_product_labels");
  const [unvisitedBytes] = useModelState<DataView>("unvisited_bytes");
  const [dose] = useModelState<number | null>("dose_e_per_A2");
  const [pointDoseValue] = useModelState<Parameters<typeof measuredPointDose>[0]>("point_dose");
  const doseFrame = model.get("live_phase_preview");
  const pointExposure = measuredPointDose(pointDoseValue, doseFrame);
  // Positions a sparse path never visited (a star, random points): drawn blank, whatever image is in view, and so is
  // the pattern at such a position (the scan holds the mean pattern there, which was never measured).
  const unvisited = React.useMemo(() => unvisitedMask(unvisitedBytes, shapeRows, shapeCols),
                                  [unvisitedBytes, shapeRows, shapeCols]);
  const frameBytes = React.useMemo(
    () => (showingLivePreview ? receivedFrameBytes : unvisitedPattern(receivedFrameBytes, unvisited, posRow * shapeCols + posCol,
                                                             detRows * detCols)),
    [showingLivePreview, receivedFrameBytes, unvisited, posRow, posCol, shapeCols, detRows, detCols]);
  const [viProductMapFrames] = useModelState<number>("vi_product_map_frames");
  const [viProductMapsBytes] = useModelState<DataView>("vi_product_maps_bytes");
  const [viProductStreamedLabels] = useModelState<string[]>("vi_product_streamed");
  // Images the kernel attaches to a scan come one scan at a time (`vi_product_image`); a count of them redraws.
  const streamedProducts = React.useMemo(() => streamedProductsOf(model), [model]);
  const [streamedProductsVersion, setStreamedProductsVersion] = React.useState(0);
  React.useEffect(() => {
    const receive = (content: ProductImageMessage, buffers?: DataView[]) => {
      if (content?.type !== "vi_product_image") return;
      if (streamedProducts.write(content, floatValues(buffers?.[0]))) setStreamedProductsVersion(streamedProducts.version());
    };
    model.on("msg:custom", receive);
    return () => model.off("msg:custom", receive);
  }, [model, streamedProducts]);
  const [, setDirectRequest] = useModelState<string>("direct_request");
  // A preset button asks the kernel (or, offline, the browser backend) to place the detector.
  const [, requestViPreset] = useModelState<string>("_preset_request");
  const [directStatus] = useModelState<string>("direct_status");
  const [directBusy] = useModelState<boolean>("direct_busy");
  const [directEnabled] = useModelState<boolean>("direct_enabled");
  const [directTrials, setDirectTrials] = useModelState<number>("direct_trials");
  const [directTilt, setDirectTilt] = useModelState<boolean>("direct_tilt");
  // quantem.gpu's two direct ptychography fits: tilt-corrected (default) and tilt=False
  const directMethod = directTilt !== false ? "tilt" : "tilt0";
  const [directRefinement, setDirectRefinement] = useModelState<"auto" | null>("direct_refinement");
  const [directLockC10, setDirectLockC10] = useModelState<boolean>("direct_lock_C10");
  const [directLockC12, setDirectLockC12] = useModelState<boolean>("direct_lock_C12");
  const [directBrightFieldPixels] = useModelState<number>("direct_bright_field_pixels");
  const [directC10Nm, setDirectC10Nm] = useModelState<number>("direct_C10_nm");
  const [directC12Nm, setDirectC12Nm] = useModelState<number>("direct_C12_nm");
  const [directPhi12Deg, setDirectPhi12Deg] = useModelState<number>("direct_phi12_deg");
  const [directRotationDeg, setDirectRotationDeg] = useModelState<number>("direct_scan_detector_rotation_deg");
  const [directCalibrationJson] = useModelState<string>("direct_calibration_json");
  const [directCalibrationFilename] = useModelState<string>("direct_calibration_filename");

  // ROI state
  const [storedRoiRadius] = useModelState<number>("roi_radius");
  const [storedRoiRadiusInner] = useModelState<number>("roi_radius_inner");
  const [localRadii, setLocalRadii] = React.useState<[number, number] | null>(null);
  const localRadiiRef = React.useRef<[number, number] | null>(null);
  const roiRadius = (preview?.frozen ? liveDetectorView?.radius : localRadii?.[0])
    ?? liveDetectorView?.radius ?? storedRoiRadius * detectorScale;
  const roiRadiusInner = (preview?.frozen ? liveDetectorView?.inner : localRadii?.[1])
    ?? liveDetectorView?.inner ?? storedRoiRadiusInner * detectorScale;
  const [storedRoiMode, setRoiMode] = useModelState<string>("roi_mode");
  const [storedRoiWidth, setRoiWidth] = useModelState<number>("roi_width");
  const [storedRoiHeight, setRoiHeight] = useModelState<number>("roi_height");
  const roiMode = liveDetectorView?.mode ?? storedRoiMode;
  const roiWidth = liveDetectorView?.width ?? storedRoiWidth;
  const roiHeight = liveDetectorView?.height ?? storedRoiHeight;

  // VI min/max (viDataMin/viDataMax) are derived JS-side from virtual_image_bytes below.
  // Keeping them out of Python traits avoids a comm-message ordering race where
  // bytes from click N arrive with min/max from click N-1.

  // Detector calibration (for presets)
  const [storedBrightFieldRadiusPx] = useModelState<number>("bright_field_radius_px");
  const [storedRoiActive] = useModelState<boolean>("roi_active");
  const [storedBrightFieldCenterColPx] = useModelState<number>("bright_field_center_col_px");
  const [storedBrightFieldCenterRowPx] = useModelState<number>("bright_field_center_row_px");
  const brightFieldRadiusPx = liveDetectorView?.bfRadius ?? storedBrightFieldRadiusPx;
  const roiActive = liveDetectorView?.active ?? storedRoiActive;
  const brightFieldCenterColPx = liveDetectorView?.bfCol ?? storedBrightFieldCenterColPx;
  const brightFieldCenterRowPx = liveDetectorView?.bfRow ?? storedBrightFieldCenterRowPx;

  // Frame animation state (5D time/tilt series)
  const [frameIdx, setFrameIdxState] = useModelState<number>("frame_idx");
  const [streamSourceIds = []] = useModelState<string[]>("_stream_source_ids");
  // A view embedded in a host panel (the scanning GUI's narrow column beside its controls): its panels touch and it
  // has no padding, so the images get every pixel and no page background shows between them. A notebook viewer,
  // streaming or not, keeps its gap and padding.
  const [embedded] = useModelState<boolean>("embedded");
  const panelGap = embedded ? 0 : PANEL_GAP;
  React.useEffect(() => {
    streamedProducts.keep(streamSourceIds);
    setStreamedProductsVersion(streamedProducts.version());
  }, [streamSourceIds, streamedProducts]);
  // A scan chosen in a live session is shown once the kernel answers. Until then the slider and the next
  // step start from the choice, not from the scan still on screen: quick steps each move one scan, and
  // the kernel is asked for one scan at a time, the newest choice last (scanChoice).
  const scanChoice = React.useMemo(() => createScanChoice(source => {
    model.set("_stream_selected_source", source);
    model.save_changes();
  }), [model]);
  const [chosenSource, setChosenSource] = React.useState<string | null>(null);
  const setFrameIdx = React.useCallback((value: React.SetStateAction<number>) => {
    if (!streamSourceIds.length || model.get("offline")) { setFrameIdxState(value); return; }
    const shown = Math.round(Number(model.get("frame_idx") || 0));
    const from = chosenFrameIndex(scanChoice.pending(), streamSourceIds, shown);
    const source = streamSourceIds[typeof value === "function" ? value(from) : value];
    if (source === undefined) return;
    dismissFrozenLive();
    scanChoice.choose(source, streamSourceIds[shown]);
    setChosenSource(scanChoice.pending());
  }, [dismissFrozenLive, model, scanChoice, setFrameIdxState, streamSourceIds]);
  React.useEffect(() => {
    scanChoice.shown(streamSourceIds[frameIdx]);
    setChosenSource(scanChoice.pending());
  }, [frameIdx, scanChoice, streamSourceIds]);
  const chosenFrameIdx = chosenFrameIndex(chosenSource, streamSourceIds, frameIdx);
  const [nFrames] = useModelState<number>("n_frames");
  const [frameDimLabel] = useModelState<string>("frame_dim_label");
  // Printed by number ("41" for "series_41"); the scan's identity is `_stream_source_ids`, not its label.
  const [frameNames] = useModelState<string[]>("frame_labels");
  const frameLabels = React.useMemo(() => frameNames?.map(shortScanName), [frameNames]);
  // A Live frame (live_<n>) replaces the one before and is never kept: the Dataset row counts kept scans only.
  const keptFrames = keptScanCount(frameNames, nFrames);
  // When a stream ends the Dataset selection goes to the scan just taken (once it is among the kept
  // scans), so the image, the slider and the title name the scan the operator was watching.
  const streamedScanRef = React.useRef<string | null>(null);
  if (liveScan && streaming) streamedScanRef.current = liveScan;
  React.useEffect(() => {
    const scan = streamedScanRef.current;
    if (streaming || !scan) return;
    if (isLiveFrame(scan)) { streamedScanRef.current = null; return; }
    const index = frameNames ? frameNames.indexOf(scan) : -1;
    if (index < 0) return;
    streamedScanRef.current = null;
    if (index !== frameIdx) setFrameIdx(index);
  }, [frameIdx, frameNames, setFrameIdx, streaming]);
  // Scans of different sizes: one group per size, one button each (11-16)
  const [sizeGroups] = useModelState<string[]>("size_groups");
  const [sizeGroup, setSizeGroup] = useModelState<number>("size_group");
  const chooseSizeGroup = (index: number) => {
    dismissFrozenLive();
    setSizeGroup(index);
  };
  const [framePlaying, setFramePlaying] = useModelState<boolean>("frame_playing");
  const [frameLoop, setFrameLoop] = useModelState<boolean>("frame_loop");
  const [frameFps, setFrameFps] = useModelState<number>("frame_fps");
  const [frameReverse, setFrameReverse] = useModelState<boolean>("frame_reverse");
  const [frameBoomerang, setFrameBoomerang] = useModelState<boolean>("frame_boomerang");
  const [viewMode, setViewMode] = useModelState<string>("view_mode");
  const returnToRetained = () => {
    if (preview?.frozen && isLiveFrame(frameNames?.[chosenFrameIdx])) {
      for (let idx = nFrames - 1; idx >= 0; idx--) {
        if (!isLiveFrame(frameNames?.[idx])) { setFrameIdx(idx); return; }
      }
    }
    dismissFrozenLive();
  };
  const [compareCols, setCompareCols] = useModelState<number>("compare_columns");
  const [compareVirtualImageBytes] = useModelState<DataView>("compare_virtual_image_bytes");
  const [streamCompareImages, setStreamCompareImages] = React.useState<DataView | null | undefined>(
    () => initialStreamPanels(model));
  const [comparePanelCountState] = useModelState<number>("compare_panel_count");
  const [comparePanelIndicesState] = useModelState<number[]>("compare_panel_indices");
  // A new view of an existing live model waits for its canonical full snapshot.
  const comparePanelCount = streamCompareImages === undefined ? 0 : comparePanelCountState;
  const comparePanelIndices = streamCompareImages === undefined ? [] : comparePanelIndicesState;
  const [compareStatus] = useModelState<string>("compare_status");
  const [compareDpMode, setCompareDpMode] = useModelState<string>("compare_dp_mode");
  const [compareDiffractionBytes] = useModelState<DataView>("compare_diffraction_bytes");
  const [compareDiffractionIndices] = useModelState<number[]>("compare_diffraction_indices");
  const [compareGroupMode, setCompareGroupMode] = useModelState<string>("compare_group_mode");
  const [comparePageIdx, setComparePageIdx] = useModelState<number>("compare_page_idx");
  const [comparePageCount] = useModelState<number>("compare_page_count");
  const [compareMaxPanels] = useModelState<number>("compare_max_panels");
  const [comparePanelOrder, setComparePanelOrder] = useModelState<number[]>("compare_panel_order");
  const [compareHiddenPanels, setCompareHiddenPanels] = useModelState<number[]>("compare_hidden_panels");
  const [compareStarredPanels, setCompareStarredPanels] = useModelState<number[]>("compare_starred_panels");

  React.useEffect(() => connectStreamDisplay(model, setStreamCompareImages), [model]);

  // Profile line state (synced with Python)
  const [profileLine, setProfileLine] = useModelState<{row: number; col: number}[]>("profile_line");
  const [profileWidth] = useModelState<number>("profile_width");

  // ─────────────────────────────────────────────────────────────────────────
  // Local State (UI-only, not synced to Python)
  // ─────────────────────────────────────────────────────────────────────────
  const [localKCol, setLocalKCol] = React.useState(roiCenterCol);
  const [localKRow, setLocalKRow] = React.useState(roiCenterRow);
  const [retainedPosRow, setLocalPosRow] = React.useState(posRow);
  const [retainedPosCol, setLocalPosCol] = React.useState(posCol);
  const visitProbeKey = showingLivePreview && preview && (preview.visitPath || (preview.frozen && !preview.regional))
    && isLiveFrame(preview.scan)
    ? `${preview.scan.slice(0, -6)}:${shapeRows}×${shapeCols}×${detRows}×${detCols}` : "";
  const [visitProbe, setVisitProbe] = React.useState<{ row: number; col: number } | null>(null);
  const [visitPattern, setVisitPattern] = React.useState<{
    row: number; col: number; scan: string; dp: DataView;
  } | null>(null);
  const visitPatternRef = React.useRef(visitPattern);
  const localPosRow = (visitProbeKey && visitProbe) ? visitProbe.row : retainedPosRow;
  const localPosCol = (visitProbeKey && visitProbe) ? visitProbe.col : retainedPosCol;
  const visitRequests = React.useMemo(() => detectorChannel(detectorViewId(), request => {
    const shown = visitPatternRef.current;
    const previousScan = shown?.row === request.center[0] && shown?.col === request.center[1] ? shown.scan : undefined;
    model.send({type: "show4dstem_live_probe", ...request, scan: model.get("live_phase_preview")?.scan,
      previous_scan: previousScan});
  }, (reply, buffers) => {
    const frame = model.get("live_phase_preview") as LiveFrame | undefined;
    const dp = buffers?.[0];
    if (reply.status === "complete" && frame && reply.scan && reply.scan === frame.scan && dp
        && dp.byteLength === (frame.detRows ?? 0) * (frame.detCols ?? 0) * 4) {
      const pattern = {row: reply.center[0], col: reply.center[1], scan: reply.source_scan ?? reply.scan, dp};
      visitPatternRef.current = pattern;
      setVisitPattern(pattern);
    }
  }, "show4dstem_live_probe_receipt"), [model]);
  React.useEffect(() => {
    model.on("msg:custom", visitRequests.receive);
    return () => { model.off("msg:custom", visitRequests.receive); visitRequests.clear(); };
  }, [model, visitRequests]);
  React.useEffect(() => {
    visitRequests.clear();
    setVisitProbe(null);
    visitPatternRef.current = null;
    setVisitPattern(null);
  }, [visitProbeKey, visitRequests]);
  React.useEffect(() => {
    if (!visitProbeKey || !visitProbe || !preview) return;
    const {row, col} = visitProbe;
    if (visitPattern?.scan === preview.scan && visitPattern.row === row && visitPattern.col === col) return;
    visitRequests.request(row, col);
    // A later interlace pass may be the first to measure this position.
    let remaining = preview.frozen ? 5 : Infinity;
    const retry = window.setInterval(() => {
      if (remaining > 0 && !visitRequests.isPending()) {
        remaining--;
        visitRequests.request(row, col);
      } else if (remaining === 0) window.clearInterval(retry);
    }, 150);
    return () => window.clearInterval(retry);
  }, [visitProbeKey, visitProbe, visitPattern, preview?.scan, preview?.frozen, visitRequests]);
  const scanPositionPendingRef = React.useRef<[number, number] | null>(null);
  const scanPositionRafRef = React.useRef<number | null>(null);
  const scanPositionOptimisticRef = React.useRef<[number, number] | null>(null);
  const scanPositionCurrentRef = React.useRef<[number, number]>([Math.round(posRow), Math.round(posCol)]);
  const positionRequests = React.useMemo(() => detectorChannel(detectorViewId(), request => {
    model.send({type: "show4dstem_position", version: 1, ...request,
      context: interactionContext(model, "frame_idx vi_roi_mode compare_dp_mode")});
  }, reply => {
    if (reply.status !== "rejected") return;
    scanPositionOptimisticRef.current = null;
    scanPositionCurrentRef.current = [Number(model.get("pos_row")), Number(model.get("pos_col"))];
    setLocalPosRow(scanPositionCurrentRef.current[0]);
    setLocalPosCol(scanPositionCurrentRef.current[1]);
  }, "show4dstem_position_receipt", 2), [model]);
  React.useEffect(() => {
    const clear = () => {
      positionRequests.clear();
      scanPositionOptimisticRef.current = null;
      scanPositionPendingRef.current = null;
      scanPositionLiveRef.current = null;
      if (scanPositionRafRef.current !== null) cancelAnimationFrame(scanPositionRafRef.current);
      scanPositionRafRef.current = null;
      scanPositionCurrentRef.current = [Number(model.get("pos_row")), Number(model.get("pos_col"))];
      setLocalPosRow(scanPositionCurrentRef.current[0]);
      setLocalPosCol(scanPositionCurrentRef.current[1]);
    };
    const onFrame = () => { if (!model.get("_stream_selected_source")) clear(); };
    const stop = () => positionRequests.stop();
    model.on("msg:custom", positionRequests.receive);
    model.on("change:frame_idx", onFrame);
    model.on("change:_stream_selected_source change:vi_roi_mode change:compare_dp_mode", clear);
    model.on("comm_live_update comm:close destroy", stop);
    return () => {
      stop(); model.off("msg:custom", positionRequests.receive);
      model.off("change:frame_idx", onFrame);
      model.off("change:_stream_selected_source change:vi_roi_mode change:compare_dp_mode", clear);
      model.off("comm_live_update comm:close destroy", stop);
    };
  }, [model, positionRequests]);
  const scanPositionLiveRef = React.useRef<[number, number] | null>(null);
  const drawViUiNowRef = React.useRef<(() => void) | null>(null);
  const writeQueuedScanPosition = React.useCallback(() => {
    const pending = scanPositionPendingRef.current;
    if (!pending) return;
    const [row, col] = pending;
    scanPositionPendingRef.current = null;
    if (visitProbeKey) {
      setVisitProbe({row, col});
      return;
    }
    scanPositionCurrentRef.current = [row, col];
    scanPositionLiveRef.current = [row, col];
    drawViUiNowRef.current?.();
    setLocalPosRow(row);
    setLocalPosCol(col);
    if (!model.get("offline") && positionRequests.request(row, col)) return;
    model.set("pos_row", row);
    model.set("pos_col", col);
    model.save_changes();
  }, [model, positionRequests, visitProbeKey]);
  const detectorContext = "frame_idx vi_source view_mode compare_page_idx roi_mode roi_radius roi_radius_inner roi_width roi_height";
  const centerRequests = React.useMemo(() => detectorChannel(detectorViewId(), request => {
    model.send({ type: "show4dstem_detector", version: 1, ...request,
      context: interactionContext(model, detectorContext) });
  }, () => {
    if (dpRoiInteractiveRef.current || roiCenterPendingRef.current) return;
    const scale = detectorScaleRef.current;
    setLocalKRow((Number(model.get("roi_center_row")) + 0.5) * scale - 0.5);
    setLocalKCol((Number(model.get("roi_center_col")) + 0.5) * scale - 0.5);
  }), [model]);
  React.useEffect(() => {
    const cancel = () => {
      centerRequests.clear(); roiCenterPendingRef.current = null;
      if (roiCenterRafRef.current !== null) cancelAnimationFrame(roiCenterRafRef.current);
      roiCenterRafRef.current = null;
    };
    const onFrame = () => { if (!model.get("_stream_selected_source")) cancel(); };
    const changes = `${detectorContext.replace("frame_idx", "_stream_selected_source")} _preset_request offline`.split(" ").map(name => `change:${name}`).join(" ");
    model.on("change:frame_idx", onFrame);
    const disconnect = () => { cancel(); centerRequests.stop(); };
    model.on("msg:custom", centerRequests.receive);
    model.on(changes, cancel);
    model.on("comm_live_update comm:close destroy", disconnect);
    return () => { disconnect(); model.off("change:frame_idx", onFrame); model.off("msg:custom", centerRequests.receive);
      model.off(changes, cancel); model.off("comm_live_update comm:close destroy", disconnect); };
  }, [model, centerRequests]);
  // Offline rendering still uses canonical local traits; live requests pipeline one computation.
  const writeRoiCenterModel = React.useCallback((row: number, col: number) => {
    const scale = detectorScaleRef.current;
    row = (row + 0.5) / scale - 0.5;
    col = (col + 0.5) / scale - 0.5;
    if (!model.get("offline") && commLive && model.get("vi_source") === "roi"
        && centerRequests.request(row, col)) {
      return;
    }
    model.set("roi_center_row", row);
    model.set("roi_center_col", col);
    model.set("roi_center", [row, col]);
    model.save_changes();
  }, [model, centerRequests, commLive]);
  const queueScanPosition = React.useCallback((row: number, col: number) => {
    const current = scanPositionPendingRef.current
      ?? (visitProbeKey ? visitProbe && [visitProbe.row, visitProbe.col]
        : scanPositionOptimisticRef.current ?? scanPositionCurrentRef.current);
    if (current && current[0] === row && current[1] === col) return;
    scanPositionPendingRef.current = [row, col];
    if (!visitProbeKey) {
      scanPositionOptimisticRef.current = [row, col];
      scanPositionLiveRef.current = [row, col];
      drawViUiNowRef.current?.();
    }
    if (scanPositionRafRef.current === null) {
      scanPositionRafRef.current = requestAnimationFrame(() => {
        scanPositionRafRef.current = null;
        writeQueuedScanPosition();
      });
    }
  }, [visitProbeKey, visitProbe, writeQueuedScanPosition]);
  const flushScanPosition = React.useCallback(() => {
    if (scanPositionRafRef.current !== null) {
      cancelAnimationFrame(scanPositionRafRef.current);
      scanPositionRafRef.current = null;
    }
    writeQueuedScanPosition();
  }, [writeQueuedScanPosition]);
  React.useEffect(() => {
    return () => {
      if (scanPositionRafRef.current !== null) {
        cancelAnimationFrame(scanPositionRafRef.current);
        scanPositionRafRef.current = null;
      }
    };
  }, []);
  const [isDraggingDP, setIsDraggingDP] = React.useState(false);
  const dpPointerOwner = React.useMemo(() => createDpPointerOwner(), []);
  // rAF coalescing for ROI drag: collapse rapid mousemove events into ≤1
  // Python comm message per animation frame. Without this, drag fires 60+
  // events/sec at >100ms Python compute each → queue piles up → laggy UX.
  const roiCenterPendingRef = React.useRef<[number, number] | null>(null);
  const roiCenterRafRef = React.useRef<number | null>(null);
  const flushRoiCenter = React.useCallback((paint = true) => {
    if (roiCenterPendingRef.current) {
      const [row, col] = roiCenterPendingRef.current;
      writeRoiCenterModel(row, col);
      roiCenterPendingRef.current = null;
      setLocalKRow(row);
      setLocalKCol(col);
    }
    if (paint) roiCenterRafRef.current = null;
  }, [writeRoiCenterModel]);
  const queueRoiCenter = React.useCallback((row: number, col: number) => {
    roiCenterPendingRef.current = [row, col];
    if (roiCenterRafRef.current === null) {
      roiCenterRafRef.current = requestAnimationFrame(() => flushRoiCenter());
    }
  }, [flushRoiCenter]);
  // Radius drags keep the latest geometry in refs (read by the DP overlay and
  // the live recompute) and write the model at most once per animation frame.
  const roiRadiusPendingRef = React.useRef<number | null>(null);
  const roiRadiusInnerPendingRef = React.useRef<number | null>(null);
  const roiRadiusRafRef = React.useRef<number | null>(null);
  const radiusContext = "frame_idx vi_source view_mode compare_page_idx roi_mode roi_center_row roi_center_col";
  const clearLocalRadii = React.useCallback(() => {
    localRadiiRef.current = null;
    setLocalRadii(null);
  }, []);
  const radiusRequests = React.useMemo(() => detectorChannel(detectorViewId(), request => {
    const {center, ...identity} = request;
    const radii = [center[0], model.get("roi_mode") === "annular" ? center[1] : 0];
    model.send({type: "show4dstem_detector_radius", version: 1, ...identity, radii,
      context: interactionContext(model, radiusContext)});
  }, () => {
    if (!dpRoiInteractiveRef.current && !roiRadiusPendingRef.current
        && roiRadiusInnerPendingRef.current === null) clearLocalRadii();
  }, "show4dstem_detector_radius_receipt", 2), [model, clearLocalRadii]);
  React.useEffect(() => {
    const clear = () => {
      radiusRequests.clear();
      if (roiRadiusRafRef.current !== null) cancelAnimationFrame(roiRadiusRafRef.current);
      roiRadiusRafRef.current = null;
      roiRadiusPendingRef.current = null;
      roiRadiusInnerPendingRef.current = null;
      clearLocalRadii();
    };
    const stop = () => { clear(); radiusRequests.stop(); };
    const onFrame = () => { if (!model.get("_stream_selected_source")) clear(); };
    const changes = `${radiusContext.replace("frame_idx", "_stream_selected_source")} _preset_request offline`.split(" ").map(name => `change:${name}`).join(" ");
    model.on("change:frame_idx", onFrame);
    model.on("msg:custom", radiusRequests.receive);
    model.on(changes, clear);
    model.on("comm_live_update comm:close destroy", stop);
    return () => {
      // React may replay effect setup, so cleanup must leave the channel reusable.
      clear();
      model.off("change:frame_idx", onFrame);
      model.off("msg:custom", radiusRequests.receive);
      model.off(changes, clear);
      model.off("comm_live_update comm:close destroy", stop);
    };
  }, [model, radiusRequests, clearLocalRadii]);
  const flushRoiRadius = React.useCallback((paint = true) => {
    if (paint && roiRadiusRafRef.current !== null) cancelAnimationFrame(roiRadiusRafRef.current);
    const updates: Record<string, number> = {};
    if (roiRadiusPendingRef.current !== null) updates.roi_radius = roiRadiusPendingRef.current;
    if (roiRadiusInnerPendingRef.current !== null) updates.roi_radius_inner = roiRadiusInnerPendingRef.current;
    roiRadiusPendingRef.current = null;
    roiRadiusInnerPendingRef.current = null;
    if (Object.keys(updates).length) {
      const scale = detectorScaleRef.current;
      const outer = updates.roi_radius ?? localRadiiRef.current?.[0] ?? Number(model.get("roi_radius")) * scale;
      const inner = updates.roi_radius_inner ?? localRadiiRef.current?.[1] ?? Number(model.get("roi_radius_inner")) * scale;
      if (!model.get("offline") && commLive && model.get("vi_source") === "roi"
          && radiusRequests.request(outer / scale, inner / scale)) {
        localRadiiRef.current = [outer, inner];
        setLocalRadii([outer, inner]);
      } else {
        for (const [name, radius] of Object.entries(updates)) model.set(name, radius / scale);
        model.save_changes();
      }
    }
    if (!dpRoiInteractiveRef.current && !radiusRequests.isPending()) clearLocalRadii();
    if (paint) roiRadiusRafRef.current = null;
  }, [model, commLive, radiusRequests, clearLocalRadii]);
  const sendRoiRadius = React.useCallback((radius: number, boundary: "inner" | "outer" = "outer") => {
    if (boundary === "inner") roiRadiusInnerPendingRef.current = radius;
    else roiRadiusPendingRef.current = radius;
    if (roiRadiusRafRef.current === null) roiRadiusRafRef.current = requestAnimationFrame(() => flushRoiRadius());
  }, [flushRoiRadius]);
  React.useEffect(() => () => {
    if (roiRadiusRafRef.current !== null) cancelAnimationFrame(roiRadiusRafRef.current);
    roiRadiusPendingRef.current = null;
    roiRadiusInnerPendingRef.current = null;
  }, []);
  const dpRoiInteractiveRef = React.useRef(false);
  const requestViFinalizeRef = React.useRef<(() => void) | null>(null);
  const requestCompareViLiveRef = React.useRef<(() => void) | null>(null);
  const compareViLiveRafRef = React.useRef<number | null>(null);
  const compareViLiveInFlightRef = React.useRef(false);
  const compareViLivePendingRef = React.useRef(false);
  const requestDpFrameLiveRef = React.useRef<(() => void) | null>(null);
  const dpFrameLiveRafRef = React.useRef<number | null>(null);
  const requestCompareViLive = React.useCallback(() => {
    if (compareViLiveRafRef.current !== null) return;
    compareViLiveRafRef.current = requestAnimationFrame(() => {
      compareViLiveRafRef.current = null;
      requestCompareViLiveRef.current?.();
    });
  }, []);
  const requestDpFrameLive = React.useCallback(() => {
    if (dpFrameLiveRafRef.current !== null) return;
    dpFrameLiveRafRef.current = requestAnimationFrame(() => {
      dpFrameLiveRafRef.current = null;
      requestDpFrameLiveRef.current?.();
    });
  }, []);
  React.useEffect(() => () => {
    if (compareViLiveRafRef.current !== null) {
      cancelAnimationFrame(compareViLiveRafRef.current);
      compareViLiveRafRef.current = null;
    }
    if (dpFrameLiveRafRef.current !== null) {
      cancelAnimationFrame(dpFrameLiveRafRef.current);
      dpFrameLiveRafRef.current = null;
    }
  }, []);
  const finishDpRoiInteraction = React.useCallback(() => {
    const wasInteractive = dpRoiInteractiveRef.current;
    dpRoiInteractiveRef.current = false;
    if (wasInteractive) {
      setDpRoiInteractive(false);
    }
    if (compareViLiveRafRef.current !== null) {
      cancelAnimationFrame(compareViLiveRafRef.current);
      compareViLiveRafRef.current = null;
    }
    compareViLivePendingRef.current = false;
    flushRoiCenter();
    flushRoiRadius();
    if (wasInteractive) {
      requestAnimationFrame(() => {
        requestViFinalizeRef.current?.();
      });
    }
  }, [flushRoiCenter, flushRoiRadius]);
  const [isDraggingVI, setIsDraggingVI] = React.useState(false);
  const [isDraggingFFT, setIsDraggingFFT] = React.useState(false);
  const [fftDragStart, setFftDragStart] = React.useState<{ x: number, y: number, panX: number, panY: number } | null>(null);
  const [isDraggingResize, setIsDraggingResize] = React.useState(false);
  const [isDraggingResizeInner, setIsDraggingResizeInner] = React.useState(false); // For annular inner handle
  // Hover states are set on every pointer move; an unchanged value must not re-render the widget.
  const [isHoveringResize, setIsHoveringResize] = useChangedState(false);
  const [isHoveringResizeInner, setIsHoveringResizeInner] = useChangedState(false);
  const resizeStartRef = React.useRef<DetectorResizeStart | null>(null);
  // VI ROI drag/resize states (same pattern as DP)
  const [isDraggingViRoi, setIsDraggingViRoi] = React.useState(false);
  const [isDraggingViRoiResize, setIsDraggingViRoiResize] = React.useState(false);
  const [isHoveringViRoiResize, setIsHoveringViRoiResize] = useChangedState(false);
  const viResizeStartRef = React.useRef<DetectorResizeStart | null>(null);
  // Independent colormaps for DP and VI panels
  const [showDpColorbar, setShowDpColorbar] = useModelState<boolean>("dp_show_colorbar");
  const [maskedPixels] = useModelState<number[][]>("masked_pixels");
  const [showMaskedPixels, setShowMaskedPixels] = useModelState<boolean>("show_masked_pixels");
  const [dpColormap, setDpColormap] = useModelState<string>("dp_colormap");
  const [viColormap, setViColormap] = useModelState<string>("vi_colormap");
  // vmin/vmax percentile clipping (0-100)
  const [dpVminPct, setDpVminPct] = useModelState<number>("dp_vmin_pct");
  const [dpVmaxPct, setDpVmaxPct] = useModelState<number>("dp_vmax_pct");
  const [viVminPct, setViVminPct] = useModelState<number>("vi_vmin_pct");
  const [viVmaxPct, setViVmaxPct] = useModelState<number>("vi_vmax_pct");
  // Absolute intensity bounds (override percentile sliders when both set)
  const [traitDpVmin] = useModelState<number | null>("dp_vmin");
  const [traitDpVmax] = useModelState<number | null>("dp_vmax");
  const [traitViVmin] = useModelState<number | null>("vi_vmin");
  const [traitViVmax] = useModelState<number | null>("vi_vmax");
  // Scale mode: "linear" | "log"
  const [dpScaleMode, setDpScaleMode] = useModelState<"linear" | "log">("dp_scale_mode");
  const [viScaleMode, setViScaleMode] = useModelState<"linear" | "log">("vi_scale_mode");
  // Contrast range of the image and of the pattern: the full range of the data (the default, nothing
  // hidden), the data between two percentiles (`vi_percentiles`, `dp_percentiles`), or wherever the two
  // handles on the histogram were put. `vi_auto_contrast` is the older switch: percentiles 1 to 99.
  const [viAutoContrast, setViAutoContrast] = useModelState<boolean>("vi_auto_contrast");
  const [viPercentilesTrait, setViPercentilesTrait] = useModelState<number[] | null>("vi_percentiles");
  const [dpPercentilesTrait, setDpPercentilesTrait] = useModelState<number[] | null>("dp_percentiles");
  const [viPercentileLow, viPercentileHigh] = chosenPercentiles(viPercentilesTrait, viAutoContrast) ?? [NaN, NaN];
  const [dpPercentileLow, dpPercentileHigh] = chosenPercentiles(dpPercentilesTrait, false) ?? [NaN, NaN];
  const viPercentiles = React.useMemo((): Percentiles | null => (
    Number.isFinite(viPercentileLow) ? [viPercentileLow, viPercentileHigh] : null
  ), [viPercentileLow, viPercentileHigh]);
  const dpPercentiles = React.useMemo((): Percentiles | null => (
    Number.isFinite(dpPercentileLow) ? [dpPercentileLow, dpPercentileHigh] : null
  ), [dpPercentileLow, dpPercentileHigh]);
  const [viSmooth, setViSmooth] = useModelState<boolean>("vi_smooth");
  /** The image's Range menu: "full", a percentile pair, or "handles" (leaves the handles where they are). */
  const chooseViContrastRange = React.useCallback((choice: string) => {
    if (choice === "handles") return;
    setViAutoContrast(false);
    setViPercentilesTrait(percentilesOfChoice(choice));
    if (choice === "full") { setViVminPct(0); setViVmaxPct(100); }
  }, [setViAutoContrast, setViPercentilesTrait, setViVmaxPct, setViVminPct]);
  /** A handle moved on the image's histogram: the range is the handles' from now on. */
  const moveViContrastHandles = React.useCallback((low: number, high: number) => {
    if (model.get("vi_auto_contrast")) setViAutoContrast(false);
    if (model.get("vi_percentiles") != null) setViPercentilesTrait(null);
    setViVminPct(low); setViVmaxPct(high);
  }, [model, setViAutoContrast, setViPercentilesTrait, setViVmaxPct, setViVminPct]);
  const chooseDpContrastRange = React.useCallback((choice: string) => {
    if (choice === "handles") return;
    setDpPercentilesTrait(percentilesOfChoice(choice));
    if (choice === "full") { setDpVminPct(0); setDpVmaxPct(100); }
  }, [setDpPercentilesTrait, setDpVmaxPct, setDpVminPct]);
  const moveDpContrastHandles = React.useCallback((low: number, high: number) => {
    if (model.get("dp_percentiles") != null) setDpPercentilesTrait(null);
    setDpVminPct(low); setDpVmaxPct(high);
  }, [model, setDpPercentilesTrait, setDpVmaxPct, setDpVminPct]);

  // VI ROI state (real-space region selection for summed DP) - synced with Python
  const [viRoiMode, setViRoiMode] = useModelState<string>("vi_roi_mode");
  const [viRoiCenterRow] = useModelState<number>("vi_roi_center_row");
  const [viRoiCenterCol] = useModelState<number>("vi_roi_center_col");
  const [viRoiRadius, setViRoiRadius] = useModelState<number>("vi_roi_radius");
  const [viRoiWidth, setViRoiWidth] = useModelState<number>("vi_roi_width");
  const [viRoiHeight, setViRoiHeight] = useModelState<number>("vi_roi_height");
  // Local VI ROI center for smooth dragging
  const [localViRoiCenterRow, setLocalViRoiCenterRow] = React.useState(viRoiCenterRow || 0);
  const [localViRoiCenterCol, setLocalViRoiCenterCol] = React.useState(viRoiCenterCol || 0);
  const [viRoiDpBytes] = useModelState<DataView>("vi_roi_dp_bytes");
  const [viRoiReduce, setViRoiReduce] = useModelState<string>("vi_roi_reduce");
  const regionRequests = React.useMemo(() => latestRegion((row, col) => {
    model.set("vi_roi_center", [row, col]);
    model.save_changes();
  }, model.get("vi_roi_center") || []), [model]);
  React.useEffect(() => {
    const acknowledge = () => regionRequests.acknowledge();
    model.on("change:vi_roi_receipt", acknowledge);
    return () => { model.off("change:vi_roi_receipt", acknowledge); regionRequests.clear(); };
  }, [model, regionRequests]);
  const [webgpuDpcReady, setWebgpuDpcReady] = React.useState(false);
  const [viGpuVersion, setViGpuVersion] = React.useState(0);
  // Set by every present; an unchanged value must not re-render the widget per image.
  const [viGpuRetainedReady, setViGpuRetainedReady] = useChangedState(false);
  const viGpuImageRef = React.useRef<ViGpuImage | null>(null);
  // GPU-resident compare panels: frame index -> engine colormap slot. Written by
  // the interactive compare recompute (no readback), consumed by the grid painter.
  const [compareGpuVersion, setCompareGpuVersion] = React.useState(0);
  const compareGpuSlotsRef = React.useRef(new Map<number, number>());
  const compareGpuSnapshotRef = React.useRef<DataView | null>(null);
  const compareGpuRangesRef = React.useRef(new Map<number, { min: number; max: number }>());
  const compareGpuHistogramGenRef = React.useRef(0);
  const compareHistogramPendingSettleRef = React.useRef(false);
  const [dpRoiInteractive, setDpRoiInteractive] = React.useState(false);
  const compareRangesDirtyRef = React.useRef(false);
  const beginDpRoiInteraction = React.useCallback(() => {
    if (!dpRoiInteractiveRef.current) {
      compareGpuHistogramGenRef.current++;
      compareHistogramPendingSettleRef.current = true;
      setDpRoiInteractive(true);
    }
    dpRoiInteractiveRef.current = true;
  }, []);
  const compareGpuRenderNowRef = React.useRef<(() => void) | null>(null);
  const residentCountViewRef = React.useRef<CompareVirtualGridProps["residentCountView"]>(undefined);
  const residentCountView = React.useCallback((frame: number) => residentCountViewRef.current?.(frame) ?? null, []);
  const compareIncrementalRef = React.useRef<{
    mask: Uint32Array;
    buffers: Map<number, GPUBuffer>;
    indicesKey: string;
  } | null>(null);
  const rawVirtualImageVersionRef = React.useRef(0);
  const viGpuColormapRef = React.useRef<GPUColormapEngine | null>(null);
  const viGpuColormapDeviceRef = React.useRef<GPUDevice | null>(null);
  const viPersistentSlotBufRef = React.useRef<{ buffer: GPUBuffer; device: GPUDevice; byteLength: number } | null>(null);
  const viSlotSourceBufferRef = React.useRef<{ buffer: GPUBuffer; width: number; height: number; source: ViGpuSource } | null>(null);
  const viGpuRenderNowRef = React.useRef<(() => boolean) | null>(null);
  const virtualGpuCaptureRef = React.useRef<(() => Promise<HTMLCanvasElement>) | null>(null);
  const virtualGpuContextRef = React.useRef<{ engine: GPUColormapEngine; context: GPUCanvasContext } | null>(null);
  const fftGpuContextRef = React.useRef<{ engine: GPUColormapEngine; context: GPUCanvasContext; w: number; h: number } | null>(null);
  const fftGpuEngineRef = React.useRef<GPUFftDisplayEngine | null>(null);
  const fftGpuReadyRef = React.useRef(false);
  const [fftGpuReady, setFftGpuReady] = React.useState(false);
  const unconfigureGpuContext = React.useCallback((context: GPUCanvasContext | null | undefined) => {
    if (!context) return;
    try { context.unconfigure(); } catch {}
  }, []);
  const ensureViGpuColormap = React.useCallback((device: GPUDevice): GPUColormapEngine => {
    if (!viGpuColormapRef.current || viGpuColormapDeviceRef.current !== device) {
      unconfigureGpuContext(virtualGpuContextRef.current?.context);
      virtualGpuContextRef.current = null;
      virtualGpuCaptureRef.current = null;
      unconfigureGpuContext(fftGpuContextRef.current?.context);
      fftGpuContextRef.current = null;
      fftGpuEngineRef.current?.dispose();
      fftGpuEngineRef.current = null;
      fftGpuReadyRef.current = false;
      setFftGpuReady(false);
      if (viPersistentSlotBufRef.current) {
        try { viPersistentSlotBufRef.current.buffer.destroy(); } catch {}
        viPersistentSlotBufRef.current = null;
      }
      viSlotSourceBufferRef.current = null;
      viGpuColormapRef.current?.destroy();
      viGpuColormapRef.current = new GPUColormapEngine(device);
      viGpuColormapDeviceRef.current = device;
    }
    return viGpuColormapRef.current;
  }, [unconfigureGpuContext]);
  const clearViGpuDisplay = React.useCallback(() => {
    viSlotSourceBufferRef.current = null;
    if (!viGpuImageRef.current) return;
    viGpuImageRef.current = null;
    setViGpuVersion(version => version + 1);
  }, []);

  React.useEffect(() => () => {
    viGpuImageRef.current = null;
    viSlotSourceBufferRef.current = null;
    unconfigureGpuContext(virtualGpuContextRef.current?.context);
    virtualGpuContextRef.current = null;
    virtualGpuCaptureRef.current = null;
    unconfigureGpuContext(fftGpuContextRef.current?.context);
    fftGpuContextRef.current = null;
    if (viPersistentSlotBufRef.current) {
      try { viPersistentSlotBufRef.current.buffer.destroy(); } catch {}
      viPersistentSlotBufRef.current = null;
    }
    fftGpuEngineRef.current?.dispose();
    fftGpuEngineRef.current = null;
    fftGpuReadyRef.current = false;
    viGpuColormapRef.current?.destroy();
    viGpuColormapRef.current = null;
    viGpuColormapDeviceRef.current = null;
  }, [unconfigureGpuContext]);

  // ── Offline WebGPU compute backend ──────────────────────────────────────
  // Small datasets ship the full uint16 stack (the `_offline_stack` trait); we
  // run the virtual-image and DP-from-ROI reductions in WebGPU right here, with
  // NO Python kernel. We play Python's role: on any detector/ROI trait change we
  // recompute and set `virtual_image_bytes` / `vi_roi_dp_bytes` on the model, so
  // every existing render effect works unchanged. Detector counts are integers,
  // so the browser masked-sum (u32 accumulate) is bit-exact to the kernel.
  const [offline] = useModelState<boolean>("offline");
  // The scan region moves in one compound message, so the kernel never reduces
  // a half-moved region (new row, old column). A live kernel acknowledges each
  // region through vi_roi_receipt and the local center holds until then; in
  // offline mode we coalesce pointer moves per animation frame cleanly.
  const scanRegionPendingRef = React.useRef<[number, number] | null>(null);
  const scanRegionRafRef = React.useRef<number | null>(null);
  const writeQueuedScanRegion = React.useCallback(() => {
    const pending = scanRegionPendingRef.current;
    if (!pending) return;
    scanRegionPendingRef.current = null;
    model.set("vi_roi_center", [pending[0], pending[1]]);
    model.save_changes();
  }, [model]);
  const flushScanRegion = React.useCallback(() => {
    if (scanRegionRafRef.current !== null) {
      cancelAnimationFrame(scanRegionRafRef.current);
      scanRegionRafRef.current = null;
    }
    writeQueuedScanRegion();
  }, [writeQueuedScanRegion]);
  React.useEffect(() => () => {
    if (scanRegionRafRef.current !== null) {
      cancelAnimationFrame(scanRegionRafRef.current);
      scanRegionRafRef.current = null;
    }
    scanRegionPendingRef.current = null;
  }, []);
  const requestScanRegion = React.useCallback((row: number, col: number) => {
    if (!Number.isFinite(row) || !Number.isFinite(col)) return;
    if (offline) {
      const pending = scanRegionPendingRef.current;
      if (pending && pending[0] === row && pending[1] === col) return;
      scanRegionPendingRef.current = [row, col];
      if (scanRegionRafRef.current === null) {
        scanRegionRafRef.current = requestAnimationFrame(() => {
          scanRegionRafRef.current = null;
          writeQueuedScanRegion();
        });
      }
    } else {
      regionRequests.request(row, col);
    }
  }, [offline, regionRequests, writeQueuedScanRegion]);
  const [offlineBackendLoading, setOfflineBackendLoading] = React.useState(false);
  const [offlineBackendStatus, setOfflineBackendStatus] = React.useState("");
  const [offlineBackendError, setOfflineBackendError] = React.useState("");
  const h5SourceAvailable = Boolean(model.get("_h5_urls"));
  // A .qem viewer lists its acquisitions as page-relative URLs; served, it streams
  // them by HTTP range, and from a double-clicked file it needs the user's grant.
  const qemUrls = React.useMemo(() => JSON.parse(String(model.get("_qem_urls") || "[]")) as string[], [model]);
  const qemSourceAvailable = qemUrls.length > 0;
  const qemNeedsLocalFiles = qemSourceAvailable && globalThis.location?.protocol === "file:";
  const [qemLocalFiles, setQemLocalFiles] = React.useState<File[] | null>(null);
  const [qemSeriesLoading, setQemSeriesLoading] = React.useState(false);
  const [h5LocalFilesGranted, setH5LocalFilesGranted] = React.useState(show4DSTEMHasLocalFiles());
  const [h5LocalSourceStatus, setH5LocalSourceStatus] = React.useState("");
  const h5LocalInputRef = React.useRef<HTMLInputElement | null>(null);
  const requireLocalH5Files = (globalThis as { __QT_REQUIRE_LOCAL_H5_FILES?: boolean })
    .__QT_REQUIRE_LOCAL_H5_FILES === true;
  const localH5FolderName = React.useMemo(() => {
    try {
      const parts = decodeURIComponent(globalThis.location?.pathname || "").split("/").filter(Boolean);
      const viewerIdx = parts.lastIndexOf(".viewer");
      if (viewerIdx > 0) return parts[viewerIdx - 1];
      return parts.length >= 2 ? parts[parts.length - 2] : "";
    } catch {
      return "";
    }
  }, []);
  // The picker, the file input and a dropped folder grant files the same way;
  // the loader then resolves each master's data files by name.
  const adoptLocalFiles = React.useCallback((files: File[]) => {
    if (qemSourceAvailable) {
      const matched = matchQemFiles(qemUrls.map(qemFileName), files);
      if ("missing" in matched) {
        setH5LocalSourceStatus(`No complete QEM export: missing or duplicated ${matched.missing.join(", ")}`);
        return;
      }
      setQemLocalFiles(matched.files);
      setH5LocalSourceStatus(`${matched.files.length} local QEM file${matched.files.length === 1 ? "" : "s"} granted`);
      return;
    }
    if (!files.some(file => /\.(h5|hdf5)$/i.test(file.name))) {
      setH5LocalSourceStatus("No HDF5 files found in that folder");
      return;
    }
    setShow4DSTEMLocalFiles(files);
    setH5LocalFilesGranted(true);
    setH5LocalSourceStatus(`${files.length} local HDF5 file${files.length === 1 ? "" : "s"} granted`);
  }, [qemSourceAvailable, qemUrls]);
  const onH5LocalInput = React.useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    const files = event.target.files ? Array.from(event.target.files) : [];
    if (files.length) adoptLocalFiles(files);
  }, [adoptLocalFiles]);
  // Dropping the acquisition folder on the viewer grants it like the picker.
  // Without preventDefault the browser would open the dropped file instead.
  const browserSourceAvailable = h5SourceAvailable || qemSourceAvailable;
  const onLocalDragOver = React.useCallback((event: React.DragEvent) => {
    if (!offline || !browserSourceAvailable || !event.dataTransfer.types.includes("Files")) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  }, [browserSourceAvailable, offline]);
  const onLocalDrop = React.useCallback((event: React.DragEvent) => {
    if (!offline || !browserSourceAvailable) return;
    event.preventDefault();
    void collectDroppedFiles(event.dataTransfer).then(adoptLocalFiles)
      .catch(error => setH5LocalSourceStatus(String(error)));
  }, [adoptLocalFiles, browserSourceAvailable, offline]);
  const grantH5LocalFiles = React.useCallback(async () => {
    setH5LocalSourceStatus("");
    // .qem files are picked as files: the directory picker below collects HDF5 only.
    if (qemSourceAvailable) {
      h5LocalInputRef.current?.click();
      return;
    }
    const picker = (globalThis as Show4DSTEMWindow).showDirectoryPicker;
    if (picker) {
      try {
        const handle = await picker.call(globalThis, { mode: "read", startIn: "downloads" });
        const files = await collectShow4DSTEMLocalH5Files(
          handle as Parameters<typeof collectShow4DSTEMLocalH5Files>[0],
        );
        if (files.length) {
          adoptLocalFiles(files);
          return;
        }
        setH5LocalSourceStatus("No HDF5 files found in that folder");
      } catch (error) {
        const name = error instanceof DOMException ? error.name : "";
        if (name !== "AbortError") console.warn("Could not use directory picker for local HDF5 files", error);
      }
    }
    h5LocalInputRef.current?.click();
  }, [adoptLocalFiles, qemSourceAvailable]);
  React.useEffect(() => {
    if (!offline) {
      setWebgpuDpcReady(false);
      setOfflineBackendLoading(false);
      setOfflineBackendStatus("");
      setOfflineBackendError("");
      return;
    }
    let disposed = false;
    let detach: (() => void) | null = null;
    // A reloaded source may share the old geometry but not its counts: the
    // compare panels' mask history belongs to the source that built it.
    compareIncrementalRef.current = null;
    // Stops a .qem series between files when the viewer closes or reloads.
    const qemLoadAbort = new AbortController();
    setOfflineBackendLoading(true);
    setOfflineBackendError("");
    setOfflineBackendStatus(h5SourceAvailable || qemSourceAvailable ? "Loading WebGPU source" : "Loading offline 4D-STEM data");
    (async () => {
      const scanRows = model.get("shape_rows"), scanCols = model.get("shape_cols");
      const detectorRows = model.get("det_rows"), detectorCols = model.get("det_cols");
      // Inline mode: the embedded gzip stack. Browser HDF5 sources load below.
      const gunzip = async (compressed: Uint8Array) => new Uint8Array(await new Response(new Blob([compressed as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
      let compute: DetectorCompute | null = null;
      let cpuStack: Uint8Array | null = null;  // full decompressed stack for the per-frame probe (single-chunk only)
      const gpuChunksByCompute = new WeakMap<DetectorCompute, readonly ScanChunkBuffer[]>();
      const writeToPersistentViSlot = (
        engine: GPUColormapEngine,
        source: ViGpuSource,
        srcBuffer: GPUBuffer,
        destroySrcAfterCopy: boolean,
      ): GPUBuffer => {
        const device = engine.getDevice();
        const byteLength = Math.max(4, scanRows * scanCols * 4);
        let slotEntry = viPersistentSlotBufRef.current;
        if (!slotEntry || slotEntry.device !== device || slotEntry.byteLength !== byteLength) {
          if (slotEntry) {
            try { slotEntry.buffer.destroy(); } catch {}
          }
          const persistentBuf = device.createBuffer({
            size: byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          });
          slotEntry = { buffer: persistentBuf, device, byteLength };
          viPersistentSlotBufRef.current = slotEntry;
        }
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(srcBuffer, 0, slotEntry.buffer, 0, byteLength);
        device.queue.submit([enc.finish()]);
        if (destroySrcAfterCopy) srcBuffer.destroy();
        if (viSlotSourceBufferRef.current?.buffer !== slotEntry.buffer
            || viSlotSourceBufferRef.current.width !== scanCols
            || viSlotSourceBufferRef.current.height !== scanRows) {
          engine.adoptBuffer(VI_GPU_SLOT, slotEntry.buffer, scanCols, scanRows, "borrowed");
        }
        viSlotSourceBufferRef.current = {
          buffer: slotEntry.buffer,
          width: scanCols,
          height: scanRows,
          source,
        };
        return slotEntry.buffer;
      };
      // Multi-VOLUME (5D): several datasets, decoded LAZILY (decode-on-scrub) with a
      // small LRU of resident volumes. Only the viewed dataset (plus a few recent)
      // lives in VRAM, so it runs on a laptop regardless of how many h5 files - and
      // first paint is one decode, not N. The frame slider picks the active dataset.
      const volCache = new Map<number, DetectorCompute>();   // LRU: idx -> decoded volume
      const volLoadPromises = new Map<number, Promise<DetectorCompute | null>>();
      const inlineVolCache = new Map<number, DetectorCompute>(); // LRU for inline gzip 5D exports
      // Recent and compared volumes kept hot for instant scrub and detector drags.
      const compareResidentTarget = Math.max(3, Math.min(12, Math.max(1, Number(model.get("compare_max_panels") || 3))));
      let latestResidentVolumeIndex: number | null = null;
      let volumeCount = 0;
      let getVol: ((idx: number) => Promise<DetectorCompute | null>) | null = null;
      let initialVolumeLoad: Promise<DetectorCompute | null> | null = null;
      let h5VolumePreload: Promise<void> | null = null;
      let h5VolumePreloadDone = false;
      let qemSeries: RansResidentSeries | null = null;
      // Set once the compare grid can paint; acquisitions published before then
      // are painted by the first compare pass.
      let onQemPublished: (() => void) | null = null;
      // Browser HDF5 source: the CLI WebGPU export lists its linked masters here.
      const h5UrlsJson = model.get("_h5_urls") as string | undefined;
      const h5Urls = (() => {
        if (!h5UrlsJson) return [] as string[];
        try {
          const parsed = JSON.parse(h5UrlsJson);
          return Array.isArray(parsed) ? parsed.map((value) => String(value)).filter(Boolean) : [];
        } catch {
          return [] as string[];
        }
      })();
      // The lossless decode override (u2/uint16/native) keeps counts above 255
      // on the URL path as the local-file loader does. Native uint16 datasets
      // are decoded one at a time so the viewer never holds the full
      // collection in VRAM. That is a residency limit, not a preload target:
      // the background loader still visits every visible dataset sequentially
      // and publishes each BF/DF panel as soon as its volume is ready.
      const h5DecodeDtype = String(
        (globalThis as { __QT_H5_DECODE_DTYPE?: unknown }).__QT_H5_DECODE_DTYPE || "",
      ).toLowerCase();
      const h5UsesNativeU16 = h5DecodeDtype === "u2"
        || h5DecodeDtype === "uint16"
        || h5DecodeDtype === "native";
      const h5ResidentLimit = h5UsesNativeU16 ? 1 : compareResidentTarget;
      if (requireLocalH5Files && h5Urls.length && !show4DSTEMHasLocalFiles()) {
        if (!disposed) {
          setOfflineBackendStatus("Waiting for local HDF5 files");
          setOfflineBackendLoading(false);
        }
        return;
      }
      if (qemNeedsLocalFiles && !qemLocalFiles) {
        if (!disposed) {
          setOfflineBackendStatus("Waiting for local QEM files");
          setOfflineBackendLoading(false);
        }
        return;
      }
      const hasInlineViMaps = () => {
        const product = model.get("vi_product_maps_bytes") as DataView | undefined;
        return Boolean(product && product.byteLength > 0);
      };
      const h5FamilyBase = (sourceUrl: string): string =>
        sourceUrl.replace(/_master\.h5(?:[?#].*)?$/, "");
      const h5DataFileUrl = (sourceUrl: string, fileNumber: number): string =>
        `${h5FamilyBase(sourceUrl)}_data_${String(fileNumber).padStart(6, "0")}.h5`;
      const h5RawFileCache = new Map<string, Promise<ArrayBuffer | null>>();
      const h5FetchCached = (url: string): Promise<ArrayBuffer | null> => {
        const existing = h5RawFileCache.get(url);
        if (existing) return existing;
        const promise = fetch(url).then((resp) => resp.ok ? resp.arrayBuffer() : null);
        h5RawFileCache.set(url, promise);
        return promise;
      };
      const h5MasterInfoCache = new Map<string, Promise<ReturnType<typeof readH5MasterInfo> | null>>();
      const readH5MasterInfoCached = (sourceUrl: string, name = "master"): Promise<ReturnType<typeof readH5MasterInfo> | null> => {
        const existing = h5MasterInfoCache.get(sourceUrl);
        if (existing) return existing;
        const promise = h5FetchCached(sourceUrl).then((buffer) => buffer ? readH5MasterInfo(buffer, name) : null);
        h5MasterInfoCache.set(sourceUrl, promise);
        return promise;
      };
      const loadH5Compute = async (sourceUrl: string, label = "HDF5 source"): Promise<DetectorCompute | null> => {
        if (!disposed) setOfflineBackendStatus(`Loading ${label}`);
        let h5BadPx = new Uint32Array(0);
        const embeddedBadPxJson = model.get("_offline_bad_px") as string | undefined;
        let hasEmbeddedBadPx = false;
        if (embeddedBadPxJson) {
          try {
            const parsed = JSON.parse(embeddedBadPxJson) as number[];
            h5BadPx = new Uint32Array(parsed);
            hasEmbeddedBadPx = true;
          } catch (event) {
            console.warn("Could not parse embedded HDF5 hot-pixel mask; falling back to master HDF5 metadata", event);
          }
        }
        if (show4DSTEMHasLocalFiles() && /_master\.h5(?:[?#].*)?$/.test(sourceUrl)) {
          try {
            if (!disposed) setOfflineBackendStatus(`Loading local ${label}`);
            const sourceScanRows = show4DSTEMOptionalGlobalInt("__QT_H5_SOURCE_SCAN_ROWS", 1, 100000) ?? scanRows;
            const sourceScanCols = show4DSTEMOptionalGlobalInt("__QT_H5_SOURCE_SCAN_COLS", 1, 100000) ?? scanCols;
            const scanRegion = show4DSTEMOptionalGlobalRegion("__QT_H5_SCAN_REGION");
            const local = await loadShow4DSTEMLocalH5Master(sourceUrl, {
              scanRows: sourceScanRows,
              scanCols: sourceScanCols,
              scanRegion,
              embeddedBadPixelsJson: embeddedBadPxJson,
              decodeBatch: show4DSTEMOptionalGlobalInt("__QT_H5_DECODE_BATCH", 1, 16),
              groupSize: show4DSTEMOptionalGlobalInt("__QT_H5_LOCAL_GROUP", 1, 16),
              workerCount: show4DSTEMOptionalGlobalInt("__QT_H5_LOCAL_WORKERS", 0, 8),
              // the vendored quantem.gpu loader's own option name for the detector bin
              detBin: show4DSTEMOptionalGlobalInt("__QT_H5_DET_BIN", 1, 16),
              // The loader reads the lossless __QT_H5_DECODE_DTYPE override itself.
            });
            if (local) {
              if (!disposed) setH5LocalSourceStatus(`Local HDF5 ${local.profile.totalMs} ms`);
              if (!disposed) setOfflineBackendStatus(`Local ${label} ready in ${local.profile.totalMs} ms`);
              const created = DetectorCompute.fromGpuChunks(
                local.device,
                local.chunks,
                local.scanCount,
                local.detSize,
                local.mode,
              );
              gpuChunksByCompute.set(created, local.chunks);
              if (local.badPixels.length) created.badPx = local.badPixels;
              return created;
            }
            if (!disposed) setH5LocalSourceStatus("Selected local HDF5 files did not match this source");
            if (requireLocalH5Files) {
              throw new Error(`Selected local HDF5 files did not match ${sourceUrl}.`);
            }
          } catch (event) {
            if (requireLocalH5Files) throw event;
            if (!disposed) setH5LocalSourceStatus("Local HDF5 load failed; using URL fallback");
            if (!disposed) setOfflineBackendStatus(`Local ${label} failed; using URL fallback`);
            console.warn("Local HDF5 WebGPU load failed; falling back to URL fetch", event);
          }
        }
        if (/_master\.h5(?:[?#].*)?$/.test(sourceUrl)) {
          if (!disposed) setOfflineBackendStatus(`Reading ${label}`);
          const fetchWindow = show4DSTEMGlobalInt("__QT_H5_FETCH_WINDOW", 8, 4, 24);
          const fetchOne = async (fileNumber: number): Promise<ArrayBuffer | null> => {
            return await h5FetchCached(h5DataFileUrl(sourceUrl, fileNumber));
          };
          const inflight = new Map<number, Promise<ArrayBuffer | null>>();
          let next = 1;
          const gpuChunks: { buffer: GPUBuffer; startScan: number; nScan: number }[] = [];
          let startScan = 0, detectorSize = 0, computeMode = 1;
          let maxDataFiles = Number.POSITIVE_INFINITY;
          let h5TotalFrames = hasEmbeddedBadPx ? scanRows * scanCols : 0;
          let device: GPUDevice | null = null;
          let decodeDtype: "uint8" | "uint16" | "float32" = "uint8";
          let sourceDtype: "unknown" | "uint8" | "uint16" | "uint32" | "float32" = "unknown";
          type QueuedBslz4Spec = Bslz4Spec & {
            startScan: number;
            nScan: number;
            decodeDtype: "uint8" | "uint16" | "float32";
            sourceDtype: "uint8" | "uint16" | "uint32" | "float32";
          };
          const decodeQueue: QueuedBslz4Spec[] = [];
          const decodeBatch = show4DSTEMGlobalInt("__QT_H5_DECODE_BATCH", 4, 1, 16);
          const decodeQueueTarget = show4DSTEMGlobalInt(
            "__QT_H5_DECODE_QUEUE",
            Math.max(decodeBatch * 2, fetchWindow),
            decodeBatch,
            16,
          );
          let decodeDone = false;
          let decodeWake: (() => void) | null = null;
          let decodeSpaceWake: (() => void) | null = null;
          const wakeDecode = () => {
            const wake = decodeWake;
            decodeWake = null;
            if (wake) wake();
          };
          const wakeDecodeSpace = () => {
            const wake = decodeSpaceWake;
            decodeSpaceWake = null;
            if (wake) wake();
          };
          const nextDecodeGroup = async (): Promise<QueuedBslz4Spec[] | null> => {
            while (!decodeDone && decodeQueue.length < decodeBatch) {
              await new Promise<void>((resolve) => { decodeWake = resolve; });
            }
            if (!decodeQueue.length) return null;
            const group = decodeQueue.splice(0, Math.min(decodeBatch, decodeQueue.length));
            wakeDecodeSpace();
            return group;
          };
          const waitForDecodeSpace = async (): Promise<void> => {
            while (!decodeDone && decodeQueue.length >= decodeQueueTarget) {
              await new Promise<void>((resolve) => { decodeSpaceWake = resolve; });
            }
          };
          const decodeWorker = async (): Promise<boolean> => {
            while (true) {
              const group = await nextDecodeGroup();
              if (!group) return true;
              const groupDecodeDtype = group[0].decodeDtype;
              const groupSourceDtype = group[0].sourceDtype;
              const decoded = await decodeBslz4Batch(group, groupDecodeDtype, groupSourceDtype, decodeBatch);
              if (!decoded) return false;
              device = decoded.device;
              computeMode = decoded.mode;
              decoded.buffers.forEach((buffer, i) => {
                const spec = group[i];
                gpuChunks.push({ buffer, startScan: spec.startScan, nScan: spec.nScan });
              });
            }
          };
          try {
            const decodePromise = decodeWorker();
            try {
              const masterInfo = await readH5MasterInfoCached(sourceUrl, "master");
              if (masterInfo) {
                if (!hasEmbeddedBadPx && masterInfo.badPixels.length) h5BadPx = new Uint32Array(masterInfo.badPixels);
                h5TotalFrames = Math.max(0, Math.round(Number(masterInfo.totalFrames || h5TotalFrames || 0)));
                if (Number.isFinite(masterInfo.dataFileCount) && Number(masterInfo.dataFileCount) > 0) {
                  maxDataFiles = Math.round(Number(masterInfo.dataFileCount));
                }
              }
            } catch (event) {
              console.warn("Could not read HDF5 master metadata; continuing without detector mask/file-count bounds", event);
            }
            const initialFetchLimit = Number.isFinite(maxDataFiles)
              ? Math.min(fetchWindow, maxDataFiles)
              : fetchWindow;
            for (; next <= initialFetchLimit; next++) {
              inflight.set(next, fetchOne(next));
            }
            for (let n = 1; !disposed; n++) {
              const pending = inflight.get(n);
              if (!pending) break;
              inflight.delete(n);
              const fileBuffer = await pending;
              h5RawFileCache.delete(h5DataFileUrl(sourceUrl, n));
              if (!fileBuffer) break;
              if (!disposed) setOfflineBackendStatus(`Reading ${label}: data file ${n}`);
              const fileVolume = readH5Volume(fileBuffer, "merged");
              if (!Number.isFinite(maxDataFiles)) {
                maxDataFiles = Math.ceil((h5TotalFrames || scanRows * scanCols) / Math.max(1, fileVolume.nFrames));
              }
              detectorSize = fileVolume.detSize;
              if (sourceDtype !== "unknown" && sourceDtype !== fileVolume.srcDtype) {
                throw new Error(`Mixed HDF5 source dtypes are not supported in one browser load: ${sourceDtype} and ${fileVolume.srcDtype}.`);
              }
              sourceDtype = fileVolume.srcDtype;
              decodeDtype = fileVolume.srcDtype === "float32" ? "float32" : (h5UsesNativeU16 && fileVolume.srcDtype === "uint16") ? "uint16" : "uint8";
              {
                // Every chunk of this file, each at its own scan offset. Taking only
                // chunks[0] silently dropped all later chunks of multi-chunk files,
                // leaving the virtual image black outside the first chunk's scan rows.
                let chunkStart = startScan;
                for (const chunk of fileVolume.chunks) {
                  await waitForDecodeSpace();
                  decodeQueue.push({
                    ...chunk,
                    startScan: chunkStart,
                    nScan: chunk.nFrames,
                    decodeDtype,
                    sourceDtype: fileVolume.srcDtype,
                  });
                  chunkStart += chunk.nFrames;
                }
                wakeDecode();
              }
              startScan += fileVolume.nFrames;
              if (next <= maxDataFiles) {
                inflight.set(next, fetchOne(next));
                next++;
              }
            }
            decodeDone = true;
            wakeDecode();
            if (!(await decodePromise)) {
              throw new Error("HDF5 BSLZ4 decode failed.");
            }
          } catch (event) {
            decodeDone = true;
            wakeDecode();
            wakeDecodeSpace();
            gpuChunks.forEach((chunk) => chunk.buffer.destroy());
            throw event;
          }
          const created = device ? DetectorCompute.fromGpuChunks(device, gpuChunks, scanRows * scanCols, detectorSize, computeMode) : null;
          if (created) {
            gpuChunksByCompute.set(created, gpuChunks);
            if (h5BadPx.length) created.badPx = h5BadPx;
          }
          if (!disposed) setOfflineBackendStatus(`${label} ready`);
          return created;
        }
        if (!disposed) setOfflineBackendStatus(`Reading ${label}`);
        const h5Buffer = await (await fetch(sourceUrl)).arrayBuffer();
        try {
          const masterInfo = readH5MasterInfo(h5Buffer, "merged");
          if (masterInfo.badPixels.length) h5BadPx = new Uint32Array(masterInfo.badPixels);
        } catch (event) {
          console.warn("Could not read HDF5 hot-pixel mask; continuing without detector mask", event);
        }
        const mergedVolume = readH5Volume(h5Buffer, "merged");
        const decodeDtype = mergedVolume.srcDtype === "float32" ? "float32" : "uint8";
        let mergedStart = 0;
        const mergedSpecs = mergedVolume.chunks.map((chunk) => {
          const spec = { ...chunk, startScan: mergedStart, nScan: chunk.nFrames };
          mergedStart += chunk.nFrames;
          return spec;
        });
        const created = await DetectorCompute.createFromBslz4Chunked(mergedSpecs, scanRows * scanCols, mergedVolume.detSize, decodeDtype, mergedVolume.srcDtype);
        if (created && h5BadPx.length) created.badPx = h5BadPx;
        if (!disposed) setOfflineBackendStatus(`${label} ready`);
        return created;
      };
      if (qemUrls.length) {
        // Exact .qem counts stay encoded on the GPU and every detector change
        // decodes only the columns it adds or removes. Each acquisition is
        // authenticated as it streams in and published in file order, so its
        // panel paints as soon as it is resident, not after the whole series.
        const device = await getGPUDevice();
        if (!device) throw new Error(OFFLINE_NEEDS_WEBGPU);
        const files: QemByteFile[] = qemLocalFiles ?? (await Promise.all(qemUrls.map(url =>
          qemHttpFiles(new URL(".", new URL(url, location.href)).href, [qemFileName(url)], qemLoadAbort.signal)))).flat();
        const totalGB = files.reduce((sum, file) => sum + file.size, 0) / 1e9;
        if (!disposed) {
          setOfflineBackendStatus(`Loading ${files.length} acquisitions, ${totalGB.toFixed(1)} GB`);
          setQemSeriesLoading(files.length > 1);
        }
        let published = 0;
        const series = await RansResidentSeries.load(device, files, text => {
          if (!disposed) setOfflineBackendStatus(text && `Loading ${text}`);
        }, loaded => {
          for (let index = published; index < loaded.loadedAcquisitions; index++) {
            volCache.set(index, loaded.computes[index] as unknown as DetectorCompute);
          }
          published = loaded.loadedAcquisitions;
          latestResidentVolumeIndex = published - 1;
          if (!disposed && published === loaded.acquisitionCount) setQemSeriesLoading(false);
          onQemPublished?.();
        }, qemLoadAbort.signal);
        if (disposed) { series.dispose(); return; }
        if (series.shape?.some((size, axis) => size !== [scanRows, scanCols, detectorRows, detectorCols][axis])) {
          series.dispose();
          throw new Error("These .qem files have another scan or detector shape than this viewer; select the files it was exported with.");
        }
        qemSeries = series;
        volumeCount = files.length;
        getVol = async (idx: number) => volCache.get(Math.max(0, Math.min(files.length - 1, idx))) ?? null;
        compute = volCache.get(Math.max(0, Math.min(files.length - 1, model.get("frame_idx") | 0))) ?? volCache.get(0)!;
      } else if (h5Urls.length) {
        volumeCount = h5Urls.length;
        getVol = async (idx: number) => {
          const clamped = Math.max(0, Math.min(h5Urls.length - 1, idx));
          if (volCache.has(clamped)) return volCache.get(clamped)!;
          const existingLoad = volLoadPromises.get(clamped);
          if (existingLoad) return await existingLoad;
          const loadPromise = (async () => {
            const volume = await loadH5Compute(h5Urls[clamped], `dataset ${clamped + 1}/${h5Urls.length}`);
            if (volume) {
              volCache.set(clamped, volume);
              latestResidentVolumeIndex = clamped;
              const activeFrame = Math.max(0, Math.min(h5Urls.length - 1, model.get("frame_idx") | 0));
              evictOldVolumes(volCache, h5ResidentLimit, clamped, activeFrame);
            }
            return volume;
          })().finally(() => { volLoadPromises.delete(clamped); });
          volLoadPromises.set(clamped, loadPromise);
          return await loadPromise;
        };
        const initialIdx = Math.max(0, Math.min(h5Urls.length - 1, model.get("frame_idx") | 0));
        const startH5Preloads = (): Promise<void> => {
          if (!getVol) return Promise.resolve();
          // Visit every dataset in the background. For uint16 this remains
          // serial (preloadWindow=1) and only one detector volume is resident,
          // but its BF/DF result is retained in a display slot before moving on.
          const preloadWindow = show4DSTEMGlobalInt("__QT_H5_PRELOAD_WINDOW", 1, 1, Math.min(4, h5Urls.length));
          // Fetch the next dataset's compressed files while this one decodes,
          // two files ahead and at most 32; native uint16 keeps one volume
          // resident and skips it.
          const prefetchNext = !h5UsesNativeU16;
          const prefetchWindow = 2;
          const maxPrefetchFiles = 32;
          const order = [
            initialIdx,
            ...Array.from({ length: h5Urls.length }, (_v, i) => i).filter((i) => i !== initialIdx),
          ];
          const prefetchStarted = new Set<number>();
          const prefetchVolume = async (index: number): Promise<void> => {
            if (!prefetchNext || prefetchStarted.has(index) || !/_master\.h5(?:[?#].*)?$/.test(h5Urls[index])) return;
            prefetchStarted.add(index);
            let fileLimit = maxPrefetchFiles;
            try {
              const masterInfo = await readH5MasterInfoCached(h5Urls[index], `prefetch-${index}`);
              if (Number.isFinite(masterInfo?.dataFileCount) && Number(masterInfo?.dataFileCount) > 0) {
                fileLimit = Math.min(fileLimit, Math.round(Number(masterInfo?.dataFileCount)));
              }
            } catch (error) {
              console.warn("Show4DSTEM HDF5 prefetch could not read master metadata", error);
            }
            const inflight = new Map<number, Promise<ArrayBuffer | null>>();
            let nextFile = 1;
            for (; nextFile <= Math.min(prefetchWindow, fileLimit); nextFile++) {
              inflight.set(nextFile, h5FetchCached(h5DataFileUrl(h5Urls[index], nextFile)));
            }
            for (let n = 1; n <= fileLimit && !disposed; n++) {
              const pending = inflight.get(n);
              if (!pending) break;
              inflight.delete(n);
              const fileBuffer = await pending.catch(() => null);
              if (!fileBuffer) break;
              if (nextFile <= fileLimit) {
                inflight.set(nextFile, h5FetchCached(h5DataFileUrl(h5Urls[index], nextFile)));
                nextFile += 1;
              }
            }
          };
          let next = 0;
          const worker = async () => {
            while (!disposed) {
              const orderIndex = next++;
              if (orderIndex >= order.length) return;
              const index = order[orderIndex];
              if (prefetchNext && preloadWindow === 1 && orderIndex + 1 < order.length) {
                void prefetchVolume(order[orderIndex + 1]).catch((error) => {
                  console.warn("Show4DSTEM HDF5 compressed prefetch failed", error);
                });
              }
              try {
                const volume = await getVol!(index);
                if (volume && !disposed) {
                  latestResidentVolumeIndex = index;
                  requestCompareViLive();
                  requestDpFrameLive();
                }
              } catch (error) {
                // a background preload; the dataset loads again when the user selects it
                console.warn(`Show4DSTEM HDF5 preload of dataset ${index} failed`, error);
              }
            }
          };
          return Promise.all(Array.from({ length: Math.min(preloadWindow, order.length) }, worker)).then(() => undefined);
        };
        h5VolumePreload = startH5Preloads().finally(() => {
          h5VolumePreloadDone = true;
        });
        if (hasInlineViMaps()) {
          initialVolumeLoad = getVol(initialIdx);
        } else {
          compute = await getVol(initialIdx);
        }
        void h5VolumePreload.catch((error) => {
          console.warn("Show4DSTEM HDF5 preload failed", error);
        });
      } else {
        // Inline stack: inflate the gzip bytes (lossless); create() infers uint8 vs uint16 from the length.
        const stackView = model.get("_offline_stack") as DataView | undefined;
        if (!stackView || stackView.byteLength === 0) return;
        let stack = new Uint8Array(stackView.buffer, stackView.byteOffset, stackView.byteLength);
        stack = await gunzip(stack);
        const widgetFrames = Math.max(1, model.get("n_frames") | 0);
        const scanCount = scanRows * scanCols;
        const detSize = detectorRows * detectorCols;
        const expectedU8 = widgetFrames * scanCount * detSize;
        const expectedU16 = expectedU8 * 2;
        if (widgetFrames > 1 && (stack.byteLength === expectedU8 || stack.byteLength === expectedU16)) {
          const volumeBytes = stack.byteLength / widgetFrames;
          volumeCount = widgetFrames;
          const MAX_INLINE_RESIDENT = Math.max(3, Math.min(widgetFrames, compareResidentTarget));
          getVol = async (idx: number) => {
            if (inlineVolCache.has(idx)) return inlineVolCache.get(idx)!;
            const start = idx * volumeBytes;
            const bytes = stack.subarray(start, start + volumeBytes);
            const volume = await DetectorCompute.create(bytes, scanCount, detSize);
            if (volume) {
              inlineVolCache.set(idx, volume);
              const activeFrame = Math.max(0, Math.min(widgetFrames - 1, model.get("frame_idx") | 0));
              evictOldVolumes(inlineVolCache, MAX_INLINE_RESIDENT, idx, activeFrame);
            }
            return volume;
          };
          compute = await getVol(Math.max(0, Math.min(widgetFrames - 1, model.get("frame_idx") | 0)));
        } else {
          cpuStack = stack;  // keep for the per-frame probe (single-chunk only)
          compute = await DetectorCompute.create(stack, scanRows * scanCols, detectorRows * detectorCols);
        }
      }
      if ((!compute && !initialVolumeLoad) || disposed) {
        compute?.dispose();
        if (!disposed) {
          setOfflineBackendError(OFFLINE_NEEDS_WEBGPU);
          setOfflineBackendStatus("");
          setOfflineBackendLoading(false);
        }
        return;
      }
      // Every DetectorCompute carries the DPC and iDPC kernels, so a loaded volume
      // makes the DPC sources available.
      if (compute) setWebgpuDpcReady(true);
      // Auto-filter hot/dead detector pixels (from the HDF5 pixel_mask) so the
      // offline result matches CUDA's apply_mask path - no manual masking needed.
      const badPxJson = model.get("_offline_bad_px") as string | undefined;
      if (badPxJson && compute && compute.detSize === detectorRows * detectorCols) {
        compute.badPx = new Uint32Array(JSON.parse(badPxJson) as number[]);
      }
      const dpcMask = buildFullDetectorMask(detectorRows, detectorCols);
      const readGpuFloatBuffer = async (
        device: GPUDevice,
        buffer: GPUBuffer,
        n: number,
      ): Promise<Float32Array> => {
        if (n <= 0) return new Float32Array(0);
        const readback = device.createBuffer({
          size: Math.max(4, n * 4),
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        let mapped = false;
        try {
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(buffer, 0, readback, 0, n * 4);
          device.queue.submit([encoder.finish()]);
          await readback.mapAsync(GPUMapMode.READ);
          mapped = true;
          return new Float32Array(readback.getMappedRange().slice(0));
        } finally {
          if (mapped || readback.mapState === "mapped") {
            try { readback.unmap(); } catch {}
          }
          try { readback.destroy(); } catch {}
        }
      };
      const computeNonPow2IdpcFallback = async (
        device: GPUDevice,
        rowBuffer: GPUBuffer,
        colBuffer: GPUBuffer,
      ): Promise<Float32Array> => {
        const count = scanRows * scanCols;
        const [dpcRow, dpcCol] = await Promise.all([
          readGpuFloatBuffer(device, rowBuffer, count),
          readGpuFloatBuffer(device, colBuffer, count),
        ]);
        return computePaddedIdpcCpu(dpcRow, dpcCol, scanRows, scanCols);
      };
      const computeDpcImage = async (
        backend: DetectorCompute,
        source: DpcGpuSource,
      ): Promise<Float32Array> => {
        if (source === "iDPC") {
          if (isPow2Dims(scanRows, scanCols)) {
            return await backend.maskedIDpc(dpcMask, detectorCols, scanRows, scanCols, 0, false);
          }
          let rowRes: { buffer: GPUBuffer; n: number; cleanup?: () => void } | null = null;
          let colRes: { buffer: GPUBuffer; n: number; cleanup?: () => void } | null = null;
          try {
            rowRes = backend.maskedDpcBuffer(dpcMask, detectorCols, "row");
            colRes = backend.maskedDpcBuffer(dpcMask, detectorCols, "col");
            if (rowRes.n === 0 || colRes.n === 0) return new Float32Array(scanRows * scanCols);
            const device = backend.getDevice();
            try {
              const paddedBuf = await computePaddedIdpcGpuBuffer(
                device,
                rowRes.buffer,
                colRes.buffer,
                scanRows,
                scanCols,
              );
              try {
                return await readGpuFloatBuffer(device, paddedBuf, scanRows * scanCols);
              } finally {
                try { paddedBuf.destroy(); } catch {}
              }
            } catch (gpuError) {
              console.warn("Show4DSTEM non-pow2 GPU iDPC failed; falling back to CPU FFT", gpuError);
              return await computeNonPow2IdpcFallback(device, rowRes.buffer, colRes.buffer);
            }
          } finally {
            rowRes?.cleanup?.();
            colRes?.cleanup?.();
            try { rowRes?.buffer.destroy(); } catch {}
            try { colRes?.buffer.destroy(); } catch {}
          }
        }
        return await backend.maskedDpc(dpcMask, detectorCols, source === "DPC_row" ? "row" : "col");
      };
      type WarmRoiPresetName = "bf" | "abf" | "adf";
      type WarmRoiGeometry = {
        mode: string;
        centerRow: number;
        centerCol: number;
        radius: number;
        radiusInner: number;
        width: number;
        height: number;
      };
      type WarmViCacheEntry = {
        source: ViGpuSource;
        data: Float32Array;
        key: string;
      };
      const viWarmCache = new Map<string, WarmViCacheEntry>();
      let viWarmupStarted = false;
      let viWarmupGeneration = 0;
      let suppressViTraitRecompute = false;
      const roundedCacheValue = (value: number): string => String(Math.round(value * 1000) / 1000);
      const activeVolumeCacheKey = () => `vol:${Math.max(0, Math.round(Number(model.get("frame_idx") || 0)))}`;
      const dpcWarmCacheKey = (source: DpcGpuSource) => [
        activeVolumeCacheKey(),
        "dpc",
        source,
        `scan:${scanRows}x${scanCols}`,
        `det:${detectorRows}x${detectorCols}`,
      ].join("|");
      // The key holds exactly what buildDetectorMask reads for the mode, so two
      // detectors share a cached image only when they select the same pixels
      // (a Rect, Point or Square on the BF disk is not the BF image).
      const roiWarmCacheKey = (geometry: WarmRoiGeometry) => {
        const { mode, centerRow, centerCol } = geometry;
        const shape = mode === "point"
          ? [`at:${Math.round(centerRow)},${Math.round(centerCol)}`]
          : [
            `cr:${roundedCacheValue(centerRow)}`,
            `cc:${roundedCacheValue(centerCol)}`,
            ...(mode === "rect"
              ? [`w:${roundedCacheValue(geometry.width)}`, `h:${roundedCacheValue(geometry.height)}`]
              : [`r:${roundedCacheValue(geometry.radius)}`]),
            ...(mode === "annular" ? [`ri:${roundedCacheValue(geometry.radiusInner)}`] : []),
          ];
        return [activeVolumeCacheKey(), "roi", mode, ...shape, `scan:${scanRows}x${scanCols}`, `det:${detectorRows}x${detectorCols}`].join("|");
      };
      const currentRoiGeometry = (): WarmRoiGeometry => ({
        mode: String(model.get("roi_mode") || "circle"),
        centerRow: Number(model.get("roi_center_row")),
        centerCol: Number(model.get("roi_center_col")),
        radius: Number(model.get("roi_radius") || 0),
        radiusInner: Number(model.get("roi_radius_inner") || 0),
        width: Number(model.get("roi_width") || 0),
        height: Number(model.get("roi_height") || 0),
      });
      const presetRoiGeometry = (name: WarmRoiPresetName): WarmRoiGeometry => {
        const brightFieldRadiusPx = Math.max(1, Number(model.get("bright_field_radius_px") || 1));
        const centerRow = Number(model.get("bright_field_center_row_px") || model.get("roi_center_row") || detectorRows / 2);
        const centerCol = Number(model.get("bright_field_center_col_px") || model.get("roi_center_col") || detectorCols / 2);
        const disk = { centerRow, centerCol, width: 0, height: 0 };
        if (name === "abf") return { ...disk, mode: "annular", radius: brightFieldRadiusPx, radiusInner: Math.max(0.5, brightFieldRadiusPx * 0.5) };
        if (name === "adf") return { ...disk, mode: "annular", radius: brightFieldRadiusPx * 2, radiusInner: brightFieldRadiusPx };
        return { ...disk, mode: "circle", radius: brightFieldRadiusPx, radiusInner: 0 };
      };
      const maskForRoiGeometry = (geometry: WarmRoiGeometry): Uint32Array => {
        const traits: Record<string, number | string> = {
          roi_center_row: geometry.centerRow,
          roi_center_col: geometry.centerCol,
          roi_mode: geometry.mode,
          roi_radius: geometry.radius,
          roi_radius_inner: geometry.radiusInner,
          roi_width: geometry.width,
          roi_height: geometry.height,
        };
        return buildDetectorMask({ get: (name: string) => traits[name] }, detectorRows, detectorCols);
      };
      const dataViewForFloat32 = (data: Float32Array): DataView => (
        new DataView(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength)
      );
      const setWarmCacheEntry = (entry: WarmViCacheEntry) => {
        viWarmCache.set(entry.key, entry);
      };
      const serveWarmCacheEntry = (key: string, source: ViGpuSource): boolean => {
        if (dpRoiInteractiveRef.current) return false;
        const cached = viWarmCache.get(key);
        if (!cached || cached.source !== source || cached.data.length !== scanRows * scanCols) {
          return false;
        }
        const device = compute?.getDevice() ?? currentGPUDevice();
        if (device) {
          const engine = ensureViGpuColormap(device);
          const byteLength = Math.max(4, scanRows * scanCols * 4);
          let slotEntry = viPersistentSlotBufRef.current;
          if (!slotEntry || slotEntry.device !== device || slotEntry.byteLength !== byteLength) {
            if (slotEntry) {
              try { slotEntry.buffer.destroy(); } catch {}
            }
            slotEntry = {
              buffer: device.createBuffer({
                size: byteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
              }),
              device,
              byteLength,
            };
            viPersistentSlotBufRef.current = slotEntry;
          }
          device.queue.writeBuffer(
            slotEntry.buffer,
            0,
            cached.data.buffer as ArrayBuffer,
            cached.data.byteOffset,
            cached.data.byteLength,
          );
          if (viSlotSourceBufferRef.current?.buffer !== slotEntry.buffer
              || viSlotSourceBufferRef.current.width !== scanCols
              || viSlotSourceBufferRef.current.height !== scanRows) {
            engine.adoptBuffer(VI_GPU_SLOT, slotEntry.buffer, scanCols, scanRows, "borrowed");
          }
          viSlotSourceBufferRef.current = {
            buffer: slotEntry.buffer,
            width: scanCols,
            height: scanRows,
            source,
          };
          viGpuImageRef.current = {
            source,
            slot: VI_GPU_SLOT,
            width: scanCols,
            height: scanRows,
            rangeMode: isDpcGpuSource(source) ? "cpu" : "gpu",
            rawVersionAfter: rawVirtualImageVersionRef.current + 1,
          };
          publishVirtualImageBytes(dataViewForFloat32(cached.data));
          setViGpuVersion(version => version + 1);
          return true;
        }
        clearViGpuDisplay();
        publishVirtualImageBytes(dataViewForFloat32(cached.data));
        return true;
      };
      let dpcBufferQueue: Promise<void> = Promise.resolve();
      // Show a DPC or iDPC image straight from its GPU buffer, and read that same
      // buffer back for the stats, histogram and FFT: the kernels are
      // deterministic, so a second reduction would repeat the work (iDPC reruns
      // its three FFTs). Null when the detector mask selects no pixel.
      const computeDpcBufferImage = async (
        backend: DetectorCompute,
        source: DpcGpuSource,
      ): Promise<{ values: Promise<Float32Array> } | null> => {
        const run = async (): Promise<{ values: Promise<Float32Array> } | null> => {
          const engine = ensureViGpuColormap(backend.getDevice());
          let buffer: GPUBuffer;
          let n = 0;
          if (source === "iDPC" && !isPow2Dims(scanRows, scanCols)) {
            let rowRes: { buffer: GPUBuffer; n: number; cleanup?: () => void } | null = null;
            let colRes: { buffer: GPUBuffer; n: number; cleanup?: () => void } | null = null;
            try {
              rowRes = backend.maskedDpcBuffer(dpcMask, detectorCols, "row");
              colRes = backend.maskedDpcBuffer(dpcMask, detectorCols, "col");
              n = Math.min(rowRes.n, colRes.n);
              if (n === 0) return null;
              const device = backend.getDevice();
              try {
                buffer = await computePaddedIdpcGpuBuffer(
                  device,
                  rowRes.buffer,
                  colRes.buffer,
                  scanRows,
                  scanCols,
                );
              } catch (gpuError) {
                console.warn("Show4DSTEM non-pow2 GPU iDPC failed; falling back to CPU FFT", gpuError);
                const cpuPhase = await computeNonPow2IdpcFallback(device, rowRes.buffer, colRes.buffer);
                buffer = device.createBuffer({
                  size: Math.max(4, scanRows * scanCols * 4),
                  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
                });
                device.queue.writeBuffer(
                  buffer,
                  0,
                  cpuPhase.buffer as ArrayBuffer,
                  cpuPhase.byteOffset,
                  cpuPhase.byteLength,
                );
              }
            } finally {
              rowRes?.cleanup?.();
              colRes?.cleanup?.();
              try { rowRes?.buffer.destroy(); } catch {}
              try { colRes?.buffer.destroy(); } catch {}
            }
          } else {
            const result: { buffer: GPUBuffer; n: number; cleanup?: () => void } = source === "iDPC"
              ? await backend.maskedIDpcBuffer(dpcMask, detectorCols, scanRows, scanCols, 0, false)
              : backend.maskedDpcBuffer(dpcMask, detectorCols, source === "DPC_row" ? "row" : "col");
            buffer = result.buffer;
            n = result.n;
            // WebGPU keeps buffers alive for work already submitted, so the
            // temporaries go without waiting for the queue to drain.
            result.cleanup?.();
            if (n === 0) {
              buffer.destroy();
              return null;
            }
          }
          const persistentBuf = writeToPersistentViSlot(engine, source, buffer, true);
          // Record the copy before any later image can replace this buffer.
          const values = readGpuFloatBuffer(engine.getDevice(), persistentBuf, scanRows * scanCols);
          values.catch(() => {});
          viGpuImageRef.current = {
            source,
            slot: VI_GPU_SLOT,
            width: scanCols,
            height: scanRows,
            rangeMode: "gpu",
            rawVersionAfter: rawVirtualImageVersionRef.current + 1,
          };
          setViGpuVersion(version => version + 1);
          return { values };
        };
        const queued = dpcBufferQueue.then(run, run);
        dpcBufferQueue = queued.then(() => undefined, () => undefined);
        return await queued;
      };
      const computeRoiBufferImage = (
        backend: DetectorCompute,
        mask: Uint32Array,
      ): boolean => {
        const engine = ensureViGpuColormap(backend.getDevice());
        const { buffer, n } = backend.maskedSumBuffer(mask);
        if (n === 0) {
          buffer.destroy();
          return false;
        }
        writeToPersistentViSlot(engine, "roi", buffer, true);
        viGpuImageRef.current = {
          source: "roi",
          slot: VI_GPU_SLOT,
          width: scanCols,
          height: scanRows,
          rangeMode: "gpu",
          rawVersionAfter: dpRoiInteractiveRef.current
            ? rawVirtualImageVersionRef.current
            : rawVirtualImageVersionRef.current + 1,
        };
        if (dpRoiInteractiveRef.current && viGpuRenderNowRef.current) {
          viGpuRenderNowRef.current();
        } else {
          setViGpuVersion(version => version + 1);
        }
        return true;
      };
      const h5ProductFirstSourceUrl = (): string | null => {
        if (h5Urls.length !== 1) return null;
        const sourceUrl = h5Urls[0];
        return /_master\.h5(?:[?#].*)?$/.test(sourceUrl) ? sourceUrl : null;
      };
      const computeH5ProductFirstRoi = async (
        mask: Uint32Array,
        generation: number,
      ): Promise<Float32Array | null> => {
        const sourceUrl = h5ProductFirstSourceUrl();
        if (!sourceUrl || !show4DSTEMHasLocalFiles()) return null;
        const product = await loadShow4DSTEMLocalH5MaskedSum(sourceUrl, {
          scanRows,
          scanCols,
          embeddedBadPixelsJson: model.get("_offline_bad_px") as string | undefined,
          mask,
        });
        if (!product) return null;
        if (disposed || generation !== viRecomputeGen) {
          product.buffer.destroy();
          return null;
        }
        viSlotSourceBufferRef.current = null;
        ensureViGpuColormap(product.device).adoptBuffer(VI_GPU_SLOT, product.buffer, product.scanCols, product.scanRows);
        viGpuImageRef.current = {
          source: "roi",
          slot: VI_GPU_SLOT,
          width: product.scanCols,
          height: product.scanRows,
          rangeMode: "gpu",
          rawVersionAfter: rawVirtualImageVersionRef.current + 1,
        };
        setViGpuVersion(version => version + 1);
        return await readGpuFloatBuffer(product.device, product.buffer, product.scanRows * product.scanCols);
      };
      let viRecomputeGen = 0;
      const recomputeVI = async () => {
        const generation = ++viRecomputeGen;
        try {
          const source = model.get("vi_source");
          // In multiple view the grid owns each .qem acquisition's ROI image; the
          // hidden single image would sum the same resident image under another
          // mask and break the exact deltas of the visible panels.
          if (qemSeries && source === "roi" && model.get("view_mode") === "multiple"
              && Number(model.get("n_frames")) > 1) return;
          const product = viProductFrameView(model, scanRows, scanCols, source);
          if (product) {
            if (disposed || generation !== viRecomputeGen) return;
            clearViGpuDisplay();
            publishVirtualImageBytes(product);
            return;
          }
          if (isDpcGpuSource(source)) {
            if (serveWarmCacheEntry(dpcWarmCacheKey(source), source)) {
              return;
            }
            if (!compute) return;
            const displayed = await computeDpcBufferImage(compute, source);
            if (disposed || generation !== viRecomputeGen) return;
            if (!displayed) clearViGpuDisplay();
            const dpc = displayed ? await displayed.values : await computeDpcImage(compute, source);
            if (disposed || generation !== viRecomputeGen) return;
            setWarmCacheEntry({ source, data: dpc, key: dpcWarmCacheKey(source) });
            publishVirtualImageBytes(new DataView(dpc.buffer));
            return;
          }
          const mask = buildDetectorMask(model, detectorRows, detectorCols);
          const roiKey = roiWarmCacheKey(currentRoiGeometry());
          if (serveWarmCacheEntry(roiKey, "roi")) {
            return;
          }
          // While a single local HDF5 volume is still loading, its masked sum
          // streams from the files.
          if (!compute) {
            const h5Product = await computeH5ProductFirstRoi(mask, generation);
            if (disposed || generation !== viRecomputeGen || !h5Product) return;
            setWarmCacheEntry({ source: "roi", data: h5Product, key: roiKey });
            publishVirtualImageBytes(new DataView(h5Product.buffer));
            return;
          }
          const displayed = computeRoiBufferImage(compute, mask);
          if (!displayed) {
            clearViGpuDisplay();
          }
          if (disposed || generation !== viRecomputeGen) return;
          if (displayed && dpRoiInteractiveRef.current) {
            return;
          }
          const virtualImage = await compute!.maskedSum(mask);
          if (disposed || generation !== viRecomputeGen) return;
          setWarmCacheEntry({
            source: "roi",
            data: virtualImage,
            key: roiKey,
          });
          publishVirtualImageBytes(new DataView(virtualImage.buffer));
        } catch (error) {
          if (!disposed) {
            clearViGpuDisplay();
            console.warn("Virtual image computation failed", error);
          }
        }
      };
      const warmStandardViCache = async () => {
        // A .qem panel keeps one resident image per acquisition; warming other
        // masks on it would move the mask history its compare deltas build on.
        if (viWarmupStarted || disposed || !compute || qemSeries) {
          return;
        }
        viWarmupStarted = true;
        const warmGeneration = ++viWarmupGeneration;
        try {
          for (const preset of ["bf", "abf", "adf"] as WarmRoiPresetName[]) {
            if (disposed || warmGeneration !== viWarmupGeneration || !compute) {
              return;
            }
            const geometry = presetRoiGeometry(preset);
            const key = roiWarmCacheKey(geometry);
            if (viWarmCache.has(key)) continue;
            const data = await compute.maskedSum(maskForRoiGeometry(geometry));
            if (disposed || warmGeneration !== viWarmupGeneration) {
              return;
            }
            setWarmCacheEntry({
              source: "roi",
              data,
              key,
            });
          }
          for (const source of ["DPC_row", "DPC_col"] as DpcGpuSource[]) {
            if (disposed || warmGeneration !== viWarmupGeneration || !compute) {
              return;
            }
            const key = dpcWarmCacheKey(source);
            if (viWarmCache.has(key)) continue;
            const data = await computeDpcImage(compute, source);
            if (!data || disposed || warmGeneration !== viWarmupGeneration) {
              continue;
            }
            setWarmCacheEntry({
              source,
              data,
              key,
            });
          }
        } catch (error) {
          // the cache only pre-computes the presets; without it they are computed when picked
          console.warn("Show4DSTEM could not pre-compute the BF, ABF, ADF and DPC images", error);
        }
      };
      const resetWarmViCache = () => {
        viWarmupGeneration += 1;
        viWarmupStarted = false;
        viWarmCache.clear();
      };
      const scheduleWarmStandardViCache = () => {
        if (viWarmupStarted || disposed) return;
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            if (!disposed) {
              void warmStandardViCache();
            }
          });
        });
      };
      let compareViGen = 0;
      let compareGpuCompletion: Promise<void> = Promise.resolve();
      let compareGpuInFlight = 0;
      const comparePageState = () => {
        const total = Math.max(0, Number(model.get("n_frames") || 0));
        const mode = String(model.get("view_mode") || "single");
        if (total <= 1 || mode !== "multiple") {
          return { visible: [] as number[], page: [] as number[] };
        }
        const maxPanels = Math.max(1, Number(model.get("compare_max_panels") || total));
        const natural = Array.from({ length: total }, (_, idx) => idx);
        const rawOrder = Array.isArray(model.get("compare_panel_order")) ? model.get("compare_panel_order") as number[] : [];
        let ordered = natural;
        if (
          rawOrder.length === total
          && rawOrder.every((idx) => Number.isInteger(idx) && idx >= 0 && idx < total)
          && new Set(rawOrder).size === total
        ) {
          ordered = rawOrder.map((idx) => Number(idx));
        }
        const hidden = new Set(
          (Array.isArray(model.get("compare_hidden_panels")) ? model.get("compare_hidden_panels") as number[] : [])
            .filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < total)
            .map((idx) => Number(idx)),
        );
        const visible = ordered.filter((idx) => !hidden.has(idx));
        const pageCount = Math.max(1, Math.ceil(ordered.length / maxPanels));
        const rawPage = Math.round(Number(model.get("compare_page_idx") || 0));
        const pageIdx = Math.max(0, Math.min(pageCount - 1, rawPage));
        if (Number(model.get("compare_page_count") || 1) !== pageCount) model.set("compare_page_count", pageCount);
        if (rawPage !== pageIdx) model.set("compare_page_idx", pageIdx);
        const start = pageIdx * maxPanels;
        return {
          visible,
          page: ordered.slice(start, start + maxPanels).filter((idx) => !hidden.has(idx)),
        };
      };
      const compareVisibleIndices = () => {
        const state = comparePageState();
        return String(model.get("compare_group_mode") || "paged") === "all" ? state.visible : state.page;
      };
      // Interactive drags must never PAGE a volume: with more panels than the
      // resident LRU, recomputing every panel per drag step forces a full-volume
      // decode + eviction each time (seconds per step, permanent thrash). During
      // a drag only resident volumes update; skipped panels keep their previous
      // image (persistent stack) and catch up on the mouseup finalize.
      let comparePersistentStack: Float32Array | null = null;
      let compareLastInteractiveMs = 0;
      // Coalesce GPU-slot version bumps to one React commit per animation frame:
      // mouse moves arrive faster than paints, and each bump re-renders the grid.
      let compareGpuRafHandle = 0;
      const bumpCompareGpuVersion = () => {
        if (compareGpuRafHandle) return;
        compareGpuRafHandle = requestAnimationFrame(() => {
          compareGpuRafHandle = 0;
          setCompareGpuVersion(version => version + 1);
        });
      };
      // Fresh settled bytes supersede the drag-time GPU slots: clear them so the
      // grid falls back to the exact (bad-px-corrected, mask-normalised) images.
      const settleCompareGpuSlots = () => {
        compareIncrementalRef.current = null;
        compareRangesDirtyRef.current = false;
        if (compareGpuSlotsRef.current.size) {
          compareGpuSlotsRef.current.clear();
          compareGpuRangesRef.current.clear();
          setCompareGpuVersion(version => version + 1);
        }
      };
      const volIsResident = (idx: number): boolean =>
        !getVol || volCache.has(idx) || inlineVolCache.has(idx);
      const publishDirectCompareStack = (
        bytes: DataView,
        count: number,
        indices: number[],
      ) => {
        model.set("compare_virtual_image_bytes", bytes);
        model.set("compare_panel_count", count);
        model.set("compare_panel_indices", indices);
      };
      const recomputeCompareVI = async () => {
        if (disposed) return;
        const generation = ++compareViGen;
        const indices = compareVisibleIndices();
        if (!indices.length) return;
        const source = model.get("vi_source");
        const interactiveDrag = dpRoiInteractiveRef.current;
        // ROI compare panels render through GPU-resident slots both for the
        // initial/settled image and for drag updates. The initial frame uses a
        // full exact masked sum; subsequent geometry changes use exact deltas.
        const updateRoiCompareGpuSlots = async (): Promise<boolean> => {
          if (source !== "roi") return false;
          const engine = compute ? ensureViGpuColormap(compute.getDevice()) : null;
          if (!engine) return false;
          const detectorMask = buildDetectorMask(model, detectorRows, detectorCols);
          let slotCursor = 0;
          const batchComputes: DetectorCompute[] = [];
          const batchSlots: number[] = [];
          const batchFrames: number[] = [];
          for (const idx of indices) {
            const slot = COMPARE_GPU_SLOT_BASE + slotCursor++;
            // Do not turn a progressive refresh into an all-volume decode.
            // A completed panel keeps its GPU display slot even after the
            // native uint16 source volume has been evicted.
            // A settled/initial refresh must materialise every visible panel so
            // later detector drags can update the whole comparison grid live.
            // During the drag itself, keep the existing no-paging rule and only
            // touch volumes that are already resident.
            if (interactiveDrag && getVol && !volIsResident(idx)) continue;
            const panelCompute = getVol ? await getVol(idx) : compute;
            if (disposed || generation !== compareViGen) return false;
            if (!panelCompute || !(panelCompute instanceof DetectorCompute || isRansBatch([panelCompute]))) continue;
            batchComputes.push(panelCompute);
            batchSlots.push(slot);
            batchFrames.push(idx);
            compareGpuSlotsRef.current.set(idx, slot);
          }
          let adopted = 0;
          if (batchComputes.length) {
            const indicesKey = batchFrames.join(",");
            const previous = compareIncrementalRef.current;
            let buffers: GPUBuffer[];
            let addedPixels = 0;
            let removedPixels = 0;
            if (
              interactiveDrag
              && previous
              && previous.indicesKey === indicesKey
              && previous.mask.length === detectorMask.length
              && batchFrames.every((frame) => previous.buffers.has(frame))
            ) {
              const addedMask = new Uint32Array(detectorMask.length);
              const removedMask = new Uint32Array(detectorMask.length);
              for (let i = 0; i < detectorMask.length; i++) {
                const next = detectorMask[i] !== 0;
                const prev = previous.mask[i] !== 0;
                if (next && !prev) { addedMask[i] = 1; addedPixels++; }
                else if (!next && prev) { removedMask[i] = 1; removedPixels++; }
              }
              if (addedPixels === 0 && removedPixels === 0) return true;
              const prevBuffers = batchFrames.map((frame) => previous.buffers.get(frame)!);
              buffers = DetectorCompute.maskedSumDeltaBuffersBatch(batchComputes, prevBuffers, addedMask, removedMask).buffers;
            } else {
              buffers = DetectorCompute.maskedSumBuffersBatch(batchComputes, detectorMask).buffers;
            }
            const nextBuffers = new Map<number, GPUBuffer>();
            for (let i = 0; i < buffers.length; i++) {
              engine.adoptBuffer(batchSlots[i], buffers[i], scanCols, scanRows);
              nextBuffers.set(batchFrames[i], buffers[i]);
              adopted++;
            }
            const rangesReady = batchFrames.every((frame) => compareGpuRangesRef.current.has(frame));
            if (!interactiveDrag || !rangesReady) {
              const ranges = await engine.computeRangeBatch(batchSlots);
              ranges.forEach((range, index) => {
                const frame = batchFrames[index];
                if (frame !== undefined) compareGpuRangesRef.current.set(frame, range);
              });
              if (!interactiveDrag) compareRangesDirtyRef.current = false;
            } else {
              compareRangesDirtyRef.current = true;
            }
            // A newer pass may have adopted its own buffers during the range
            // readback and retired these; only the latest pass records the
            // buffers the next drag's delta starts from.
            if (generation === compareViGen) {
              compareIncrementalRef.current = {
                mask: new Uint32Array(detectorMask),
                buffers: nextBuffers,
                indicesKey,
              };
            }
            if (interactiveDrag) compareGpuRenderNowRef.current?.();
            compareGpuCompletion = engine.getDevice().queue.onSubmittedWorkDone().catch(() => {});
            if (interactiveDrag) await compareGpuCompletion;
            if (disposed || generation !== compareViGen) return false;
          }
          if (adopted && !interactiveDrag) {
            // A quick release alone does not make float slots current. Their
            // settled normalization must be queued before histograms resume.
            if (!disposed && generation === compareViGen && !dpRoiInteractiveRef.current)
              compareHistogramPendingSettleRef.current = false;
            bumpCompareGpuVersion();
          }
          if (batchFrames.length && !interactiveDrag) {
            model.set("compare_panel_count", indices.length);
            model.set("compare_panel_indices", indices);
          }
          return adopted > 0 || interactiveDrag;
        };
        if (await updateRoiCompareGpuSlots()) return;
        if (disposed || generation !== compareViGen) return;
        if (interactiveDrag) {
          // No engine (CPU compute fallback): keep the old throttled bytes path.
          const now = performance.now();
          if (now - compareLastInteractiveMs < 150) return;
          compareLastInteractiveMs = now;
        }
        const productStack = viProductStackForIndices(model, indices, scanRows, scanCols);
        if (productStack) {
          settleCompareGpuSlots();
          publishDirectCompareStack(productStack, indices.length, indices);
          return;
        }
        const panelPixels = scanRows * scanCols;
        const stackLength = indices.length * panelPixels;
        if (!comparePersistentStack || comparePersistentStack.length !== stackLength) {
          comparePersistentStack = new Float32Array(stackLength);
        }
        const stack = comparePersistentStack;
        if (isDpcGpuSource(source)) {
          for (let slot = 0; slot < indices.length; slot++) {
            const idx = indices[slot];
            if (interactiveDrag && !volIsResident(idx)) continue;   // keep previous pixels
            const panelCompute = getVol ? await getVol(idx) : compute;
            if (disposed || generation !== compareViGen || !panelCompute) return;
            const dpc = await computeDpcImage(panelCompute, source);
            if (disposed || generation !== compareViGen || !dpc) return;
            stack.set(dpc, slot * panelPixels);
          }
          settleCompareGpuSlots();
          // fresh copy: reusing the persistent stack's ArrayBuffer identity makes this
          // model.set a silent no-op (no change event -> stats/export/save-state stale)
          publishDirectCompareStack(new DataView(stack.slice().buffer), indices.length, indices);
          return;
        }
        const mask = buildDetectorMask(model, detectorRows, detectorCols);
        let maskArea = 0;
        for (let i = 0; i < mask.length; i++) maskArea += mask[i] ? 1 : 0;
        maskArea = Math.max(1, maskArea);
        for (let slot = 0; slot < indices.length; slot++) {
          const idx = indices[slot];
          if (interactiveDrag && !volIsResident(idx)) continue;   // keep previous pixels
          const panelCompute = getVol ? await getVol(idx) : compute;
          if (disposed || generation !== compareViGen || !panelCompute) return;
          const virtualImage = await panelCompute.maskedSum(mask);
          if (disposed || generation !== compareViGen) return;
          for (let pixel = 0; pixel < panelPixels; pixel++) {
            stack[slot * panelPixels + pixel] = virtualImage[pixel] / maskArea;
          }
        }
        settleCompareGpuSlots();
        // fresh copy: reusing the persistent stack's ArrayBuffer identity makes this
        // model.set a silent no-op (no change event -> stats/export/save-state stale)
        publishDirectCompareStack(new DataView(stack.slice().buffer), indices.length, indices);
      };
      const recomputeVisibleVirtualImages = async () => {
        const mode = String(model.get("view_mode") || "single");
        if (mode === "multiple") {
          await recomputeCompareVI();
          return;
        }
        await recomputeVI();
      };
      requestCompareViLiveRef.current = () => {
        if (compareViLiveInFlightRef.current || compareGpuInFlight >= 2) {
          compareViLivePendingRef.current = true;
          return;
        }
        compareViLivePendingRef.current = false;
        flushRoiCenter(false);
        // Keep scientific geometry current without repainting between display frames.
        flushRoiRadius(false);
        compareViLiveInFlightRef.current = true;
        void (async () => {
          await recomputeVisibleVirtualImages();
        })().catch(error => {
          if (!disposed) setOfflineBackendError(String(error));
        }).finally(() => {
          if (disposed) return;
          compareViLiveInFlightRef.current = false;
          if (compareViLivePendingRef.current && dpRoiInteractiveRef.current && compareGpuInFlight < 2) {
            compareViLivePendingRef.current = false;
            requestCompareViLive();
          } else if (!dpRoiInteractiveRef.current) {
            compareViLivePendingRef.current = false;
          }
        });
      };
      requestViFinalizeRef.current = () => {
        void (async () => {
          await compareGpuCompletion;
          if (disposed || dpRoiInteractiveRef.current) return;
          await recomputeVisibleVirtualImages();
        })().catch(error => { if (!disposed) setOfflineBackendError(String(error)); });
      };
      let dpRecomputeGen = 0;
      const recomputeDP = async () => {
        const generation = ++dpRecomputeGen;
        try {
          const mode = model.get("vi_roi_mode");
          if (!mode || mode === "off") { model.set("vi_roi_dp_bytes", new DataView(new ArrayBuffer(0))); return; }
          if (!compute) { model.set("vi_roi_dp_bytes", new DataView(new ArrayBuffer(0))); return; }
          const reduceMode = String(model.get("vi_roi_reduce") || "mean");
          const dp = await reduceComputeFramesByMode(
            compute,
            buildScanMask(model, scanRows, scanCols),
            reduceMode,
            {
              cpuStack,
              gpuChunks: gpuChunksByCompute.get(compute) ?? null,
              device: compute.getDevice(),
            },
          );
          if (disposed || generation !== dpRecomputeGen) return;
          model.set("vi_roi_dp_bytes", new DataView(dp.buffer));
        } catch (error) {
          if (!disposed) console.warn("Scan ROI DP reduction failed", error);
        }
      };
      // Pointing at a scan position normally asks the kernel for that position's raw
      // diffraction pattern (frame_bytes). With no kernel we slice it straight out of
      // the offline stack, so the DP follows the probe offline too.
      const detSize = detectorRows * detectorCols;
      const sample = (pixelIndex: number) => compute!.mode === 1 ? cpuStack![pixelIndex] : (cpuStack![pixelIndex * 2] | (cpuStack![pixelIndex * 2 + 1] << 8));
      const computeFrame = async (isCurrent: () => boolean) => {
        const scanRow = Math.max(0, Math.min(scanRows - 1, model.get("pos_row") | 0));
        const scanCol = Math.max(0, Math.min(scanCols - 1, model.get("pos_col") | 0));
        const scanIdx = scanRow * scanCols + scanCol;
        const mode = String(model.get("view_mode") || "single");
        const dpMode = String(model.get("compare_dp_mode") || "average");
        if (mode === "multiple" && dpMode !== "selected" && getVol) {
          const indices = comparePageState().page;
          if (indices.length) {
            const latestLoaded = latestResidentVolumeIndex != null && volIsResident(latestResidentVolumeIndex)
              ? latestResidentVolumeIndex
              : null;
            const averageIndices = h5VolumePreloadDone
              ? indices
              : latestLoaded != null
                ? [latestLoaded]
                : indices.filter((idx) => volIsResident(idx));
            const averaged = new Float32Array(detSize);
            let count = 0;
            for (const idx of averageIndices) {
              const source = await getVol(idx);
              if (!source) continue;
              const frame = await source.frameAt(scanIdx);
              for (let k = 0; k < detSize; k++) averaged[k] += frame[k];
              count += 1;
            }
            if (count > 0) {
              for (let k = 0; k < detSize; k++) averaged[k] /= count;
              if (!isCurrent()) return;
              model.set("frame_bytes", new DataView(averaged.buffer));
              model.save_changes();
              return;
            }
          }
        }
        // bslz4 / chunked stacks have no CPU copy -> extract the frame on the GPU.
        if (!compute) return;
        const frameIndex = Math.max(0, Math.min((volumeCount || 1) - 1, model.get("frame_idx") | 0));
        const frameSource = getVol ? await getVol(frameIndex) : compute;
        if (!frameSource || !isCurrent()) return;
        const frame = cpuStack
          ? (() => { const values = new Float32Array(detSize); const base = scanIdx * detSize; for (let k = 0; k < detSize; k++) values[k] = sample(base + k); return values; })()
          : await frameSource.frameAt(scanIdx);
        if (!isCurrent()) return;
        model.set("frame_bytes", new DataView(frame.buffer)); model.save_changes();
      };
      const frameQueue = createLatestFrameQueue(computeFrame, error => {
        if (!disposed) setOfflineBackendError(String(error));
      });
      const recomputeFrame = frameQueue.request;
      requestDpFrameLiveRef.current = () => {
        void recomputeFrame();
      };
      if (h5VolumePreload) {
        void h5VolumePreload.then(() => {
          if (disposed) return;
          frameQueue.invalidate();
          void recomputeCompareVI();
          void recomputeFrame();
        }).catch((error) => {
          console.warn("Show4DSTEM HDF5 volume preload refresh failed", error);
        });
      }
      let splittingRoiCenter = false;
      let splittingViCenter = false;
      const onVI = () => {
        if (splittingRoiCenter || suppressViTraitRecompute) return;
        if (dpRoiInteractiveRef.current) {
          requestCompareViLive();
          return;
        }
        void recomputeVI(); void recomputeCompareVI();
      };
      const onDP = () => {
        if (splittingViCenter) return;
        void recomputeDP();
        void recomputeFrame();
      };
      let posUpdateQueued = false;
      const onPos = () => {
        if (posUpdateQueued) return;
        posUpdateQueued = true;
        queueMicrotask(() => {
          posUpdateQueued = false;
          if (!disposed) recomputeFrame();
        });
      };
      const onCompareFrameSource = () => { frameQueue.invalidate(); void recomputeFrame(); };
      const onCompareGridSource = () => { frameQueue.invalidate(); void recomputeCompareVI(); void recomputeFrame(); };
      const activateCurrentVolume = async () => {
        if (!getVol) return true;
        const nVolumes = volumeCount || 1;
        const volumeIndex = Math.max(0, Math.min(nVolumes - 1, model.get("frame_idx") | 0));
        const volume = await getVol(volumeIndex);
        if (!volume) return false;
        compute = volume;
        setWebgpuDpcReady(true);
        return true;
      };
      if (initialVolumeLoad) {
        void initialVolumeLoad.then((volume) => {
          if (!volume || disposed) return;
          frameQueue.invalidate();
          compute = volume;
          setWebgpuDpcReady(true);
          void (async () => {
            if (!disposed) setOfflineBackendStatus("Rendering first diffraction pattern and virtual image");
            await recomputeFrame();
            await recomputeVI();
            if (!disposed) {
              setOfflineBackendStatus("");
              setOfflineBackendLoading(false);
            }
            scheduleWarmStandardViCache();
          })();
        }).catch((error) => {
          console.warn("Show4DSTEM background H5 load failed", error);
          if (!disposed) {
            setOfflineBackendError(error instanceof Error ? error.message : String(error));
            setOfflineBackendStatus("");
            setOfflineBackendLoading(false);
          }
        });
      }
      const recomputeActiveView = async () => {
        frameQueue.invalidate();
        const ready = await activateCurrentVolume();
        if (!ready || disposed) return;
        void recomputeVI();
        void recomputeCompareVI();
        void recomputeDP();
        void recomputeFrame();
      };
      if (qemSeries) {
        // A newly resident acquisition adds its panel, and becomes the shown
        // pattern when it is the selected dataset.
        onQemPublished = () => {
          if (disposed) return;
          if (dpRoiInteractiveRef.current) requestCompareViLive();
          else void recomputeActiveView();
        };
        void qemSeries.completion.catch(error => {
          if (disposed) return;
          setQemSeriesLoading(false);
          setOfflineBackendError(`Loading stopped: ${String(error)}. The loaded acquisitions stay available.`);
        });
        // A panel's hover reads its acquisition's exact resident counts, which
        // hold the panel's mask until the next compare pass starts.
        residentCountViewRef.current = frame => {
          const panel = volCache.get(frame) as unknown as RansDetectorCompute | undefined;
          if (disposed || !panel || dpRoiInteractiveRef.current || model.get("vi_source") !== "roi") return null;
          const generation = compareViGen;
          return {
            view: panel.set.imageViewsU32([panel.tilt], 1)[0],
            isCurrent: () => !disposed && generation === compareViGen && !dpRoiInteractiveRef.current,
          };
        };
      }
      // 5D multi-volume: the slider picks the active dataset; decode-on-scrub (LRU).
      let frameGen = 0;
      const onFrame = async () => {
        frameQueue.invalidate();
        const generation = ++frameGen;                  // ignore a stale decode if the user keeps scrubbing
        const ready = await activateCurrentVolume();
        if (generation !== frameGen || !ready) return;   // a newer scroll superseded this one
        resetWarmViCache();
        void recomputeVI(); void recomputeCompareVI(); void recomputeDP(); void recomputeFrame();
        scheduleWarmStandardViCache();
      };
      if (getVol) model.on("change:frame_idx", onFrame);
      model.on("change:view_mode", recomputeActiveView);
      await recomputeFrame();  // initial DP at mount (so the panel isn't blank)
      // BF/ABF/ADF/HAADF presets normally route through the Python kernel
      // (_preset_request -> apply_preset). With no kernel we translate them into
      // the same detector-ROI geometry here so the buttons work offline too.
      const onPreset = () => {
        const name = String(model.get("_preset_request") || "").toLowerCase();
        if (!name) return;
        const brightFieldRadiusPx = model.get("bright_field_radius_px") || 1;
        suppressViTraitRecompute = true;
        try {
          model.set("roi_active", true);
          model.set("vi_source", "roi");
          model.set("roi_center_row", model.get("bright_field_center_row_px"));
          model.set("roi_center_col", model.get("bright_field_center_col_px"));
          if (name === "bf") { model.set("roi_mode", "circle"); model.set("roi_radius_inner", 0); model.set("roi_radius", Math.max(1, brightFieldRadiusPx)); }
          else if (name === "abf") { model.set("roi_mode", "annular"); model.set("roi_radius_inner", Math.max(0.5, brightFieldRadiusPx * 0.5)); model.set("roi_radius", Math.max(1, brightFieldRadiusPx)); }
          else if (name === "adf" || name === "haadf") {
            // Show4DSTEM's preset_radii: the ring ends at the detector edge; no ring fits past it
            const centerRow = Number(model.get("bright_field_center_row_px")), centerCol = Number(model.get("bright_field_center_col_px"));
            const rows = Number(model.get("det_rows")), cols = Number(model.get("det_cols"));
            const reach = Math.max(0, Math.min(centerRow + 0.5, rows - 0.5 - centerRow, centerCol + 0.5, cols - 0.5 - centerCol));
            const radius = Math.max(1, brightFieldRadiusPx);
            const inner = radius * (name === "adf" ? 1 : 2), outer = Math.min(radius * (name === "adf" ? 2 : 4), reach);
            if (reach - inner >= 1) { model.set("roi_mode", "annular"); model.set("roi_radius_inner", inner); model.set("roi_radius", outer); }
            else console.warn(`Show4DSTEM: ${name.toUpperCase()} starts ${inner.toFixed(1)} px from the bright-field centre; this detector reaches ${reach.toFixed(1)} px. The detector ROI is unchanged.`);
          }
          model.set("_preset_request", "");  // consume so the same preset can fire again
        } finally {
          suppressViTraitRecompute = false;
        }
        // Commit the complete geometry before the request setter finishes.
        // A live notebook must read back the same detector the browser displays.
        model.save_changes();
        void recomputeVI(); void recomputeCompareVI();
      };
      // Dragging the aperture sets the COMPOUND roi_center [row, col]; the kernel
      // normally splits it into roi_center_row/col. With no kernel we split it
      // ourselves so the mask sees the dragged center (else only presets/sliders,
      // which write the scalars directly, would move the detector). Same for the
      // real-space vi_roi_center drag.
      const onRoiCenter = () => {
        const center = model.get("roi_center");
        if (Array.isArray(center) && center.length === 2) {
          splittingRoiCenter = true;
          try {
            model.set("roi_center_row", center[0]);
            model.set("roi_center_col", center[1]);
          } finally {
            splittingRoiCenter = false;
          }
        }
        if (suppressViTraitRecompute) return;
        if (dpRoiInteractiveRef.current) {
          requestCompareViLive();
          return;
        }
        void recomputeVI(); void recomputeCompareVI();
      };
      const onViCenter = () => {
        const center = model.get("vi_roi_center");
        if (Array.isArray(center) && center.length === 2 && Number.isFinite(center[0]) && Number.isFinite(center[1])) {
          splittingViCenter = true;
          try {
            model.set("vi_roi_center_row", center[0]);
            model.set("vi_roi_center_col", center[1]);
          } finally {
            splittingViCenter = false;
          }
        }
        void recomputeDP();
      };
      const viTraits = ["roi_center_row", "roi_center_col", "roi_radius", "roi_radius_inner", "roi_mode", "roi_width", "roi_height"];
      const dpTraits = ["vi_roi_center_row", "vi_roi_center_col", "vi_roi_radius", "vi_roi_mode", "vi_roi_width", "vi_roi_height", "vi_roi_reduce"];
      viTraits.forEach((trait) => model.on("change:" + trait, onVI));
      dpTraits.forEach((trait) => model.on("change:" + trait, onDP));
      model.on("change:vi_source", onVI);
      model.on("change:roi_center", onRoiCenter);
      model.on("change:vi_roi_center", onViCenter);
      model.on("change:_preset_request", onPreset);
      model.on("change:pos_row", onPos);
      model.on("change:pos_col", onPos);
      model.on("change:compare_dp_mode", onCompareFrameSource);
      model.on("change:compare_max_panels", onCompareGridSource);
      model.on("change:compare_group_mode", onCompareGridSource);
      model.on("change:compare_page_idx", onCompareGridSource);
      model.on("change:compare_panel_order", onCompareGridSource);
      model.on("change:compare_hidden_panels", onCompareGridSource);
      detach = () => {
        viTraits.forEach((trait) => model.off("change:" + trait, onVI));
        dpTraits.forEach((trait) => model.off("change:" + trait, onDP));
        model.off("change:vi_source", onVI);
        model.off("change:roi_center", onRoiCenter);
        model.off("change:vi_roi_center", onViCenter);
        model.off("change:_preset_request", onPreset);
        frameQueue.close();
        model.off("change:pos_row", onPos);
        model.off("change:pos_col", onPos);
        model.off("change:compare_dp_mode", onCompareFrameSource);
        model.off("change:compare_max_panels", onCompareGridSource);
        model.off("change:compare_group_mode", onCompareGridSource);
        model.off("change:compare_page_idx", onCompareGridSource);
        model.off("change:compare_panel_order", onCompareGridSource);
        model.off("change:compare_hidden_panels", onCompareGridSource);
        model.off("change:frame_idx", onFrame);
        model.off("change:view_mode", recomputeActiveView);
        volCache.forEach((volume) => volume.dispose()); volCache.clear();  // every cached lazy volume
        qemSeries?.dispose();
        inlineVolCache.forEach((volume) => volume.dispose()); inlineVolCache.clear();
      };
      await recomputeVI();  // initial virtual image, no interaction needed
      await recomputeCompareVI();
      if (!initialVolumeLoad && !disposed) {
        // A .qem series keeps reporting the acquisitions still loading.
        if (!qemSeries || qemSeries.loadedAcquisitions === qemSeries.acquisitionCount) setOfflineBackendStatus("");
        setOfflineBackendLoading(false);
      }
      // Fit the BF disk from the mean diffraction pattern before the presets warm.
      // On the H5/WebGPU path Python never holds the pixels, so bright_field_radius_px keeps the
      // det_size/8 guess and every BF/ABF/ADF preset samples the wrong disk: on real
      // Arina data the true radius was 54 px against a 24 px guess, so "ADF" at twice
      // bright_field_radius_px still sat inside the bright field. The pixels only exist in the
      // browser, so the fit has to happen here.
      const fitBrightFieldDiskFromMeanPattern = async (): Promise<void> => {
        if (!compute || disposed) return;
        // Only override the ratio guess; an explicit user bright_field_radius_px must win.
        const current = Number(model.get("bright_field_radius_px") || 0);
        const ratioGuess = Math.min(detectorRows, detectorCols) * 0.125;
        if (Math.abs(current - ratioGuess) > 0.51) return;
        // A few thousand scan positions fix the disk edge; reducing all of them would
        // read the whole stack and delay first paint for no extra accuracy.
        const scanCount = scanRows * scanCols;
        const stride = Math.max(1, Math.floor(scanCount / 16384));
        const scanMask = new Uint32Array(scanCount);
        for (let i = 0; i < scanCount; i += stride) scanMask[i] = 1;
        const dp = await compute.reduceFrames(scanMask, true);
        if (disposed || !dp || dp.length !== detectorRows * detectorCols) return;
        let peak = -Infinity;
        for (let i = 0; i < dp.length; i++) if (dp[i] > peak) peak = dp[i];
        const median = Float32Array.from(dp).sort()[dp.length >> 1];
        const threshold = 0.5 * (peak + median);
        // Intensity-weighted centroid of the disk interior gives a sub-pixel center;
        // the beam is not exactly on the detector center (measured 94.4, 96.6).
        let weight = 0, rowSum = 0, colSum = 0;
        for (let row = 0; row < detectorRows; row++) {
          for (let col = 0; col < detectorCols; col++) {
            const value = dp[row * detectorCols + col];
            if (value >= threshold) { weight += value; rowSum += row * value; colSum += col * value; }
          }
        }
        if (!(weight > 0)) return;
        const centerRow = rowSum / weight, centerCol = colSum / weight;
        // Radial profile, then the half-max crossing: the disk is flat inside and
        // falls off a cliff at the edge, so half-max is stable against hot pixels.
        const maxRadius = Math.ceil(Math.hypot(
          Math.max(centerRow, detectorRows - centerRow), Math.max(centerCol, detectorCols - centerCol)));
        const radialSum = new Float64Array(maxRadius + 1);
        const radialCount = new Float64Array(maxRadius + 1);
        for (let row = 0; row < detectorRows; row++) {
          for (let col = 0; col < detectorCols; col++) {
            const radius = Math.round(Math.hypot(row - centerRow, col - centerCol));
            if (radius <= maxRadius) { radialSum[radius] += dp[row * detectorCols + col]; radialCount[radius] += 1; }
          }
        }
        const profile = new Float64Array(maxRadius + 1);
        for (let i = 0; i <= maxRadius; i++) profile[i] = radialCount[i] ? radialSum[i] / radialCount[i] : 0;
        // Only radii that actually contain detector pixels carry a profile value. A
        // sub-pixel center usually leaves the radius-0 bin empty, and an empty bin
        // reads as zero, which would otherwise look like the disk edge at r=0.
        const filled: number[] = [];
        for (let i = 0; i <= maxRadius; i++) if (radialCount[i] > 0) filled.push(i);
        if (filled.length < 8) return;
        const plateau = (profile[filled[0]] + profile[filled[1]] + profile[filled[2]]) / 3;
        let background = 0, backgroundCount = 0;
        for (const i of filled.slice(-10)) { background += profile[i]; backgroundCount++; }
        background = backgroundCount ? background / backgroundCount : 0;
        const halfMax = 0.5 * (plateau + background);
        let edge = 0;
        for (const i of filled) { if (i >= 2 && profile[i] < halfMax) { edge = i; break; } }
        if (edge <= 1 || edge >= maxRadius) return;
        const previousBf = current;
        model.set("bright_field_center_row_px", centerRow);
        model.set("bright_field_center_col_px", centerCol);
        model.set("bright_field_radius_px", edge);
        // roi_radius mirrors bright_field_radius_px at construction; keep it on the fitted disk
        // unless the user has already moved it.
        if (Math.abs(Number(model.get("roi_radius") || 0) - previousBf) < 0.51) {
          model.set("roi_radius", edge);
          model.set("roi_center_row", centerRow);
          model.set("roi_center_col", centerCol);
        }
      };
      await fitBrightFieldDiskFromMeanPattern().catch((error) => {
        console.warn("Show4DSTEM BF disk fit failed; keeping the default bright_field_radius_px", error);
      });
      scheduleWarmStandardViCache();
      // Safety re-run: at first mount the offline stack / roi-detector traits can
      // still be settling, so the very first maskedSum can return an empty (zero)
      // virtual image - leaving the panel blank until the user nudges the detector.
      // A deferred recompute guarantees the BF image appears with no interaction.
      requestAnimationFrame(() => { if (!disposed) { void recomputeVI(); void recomputeCompareVI(); } });
      setTimeout(() => { if (!disposed) { void recomputeVI(); void recomputeCompareVI(); scheduleWarmStandardViCache(); } }, 200);
    })().catch((error) => {
      console.error("Show4DSTEM offline WebGPU initialization failed", error);
      if (!disposed) {
        setOfflineBackendError(error instanceof Error ? error.message : String(error));
        setOfflineBackendStatus("");
        setOfflineBackendLoading(false);
      }
    });
    return () => {
      disposed = true;
      qemLoadAbort.abort();
      residentCountViewRef.current = undefined;
      setQemSeriesLoading(false);
      compareGpuHistogramGenRef.current++;
      compareHistogramPendingSettleRef.current = true;
      compareRangesDirtyRef.current = false;
      if (roiRadiusRafRef.current !== null) cancelAnimationFrame(roiRadiusRafRef.current);
      roiRadiusRafRef.current = null;
      roiRadiusPendingRef.current = null;
      roiRadiusInnerPendingRef.current = null;
      requestViFinalizeRef.current = null;
      requestCompareViLiveRef.current = null;
      compareViLiveInFlightRef.current = false;
      compareViLivePendingRef.current = false;
      if (compareViLiveRafRef.current !== null) {
        cancelAnimationFrame(compareViLiveRafRef.current);
        compareViLiveRafRef.current = null;
      }
      requestDpFrameLiveRef.current = null;
      setWebgpuDpcReady(false);
      setOfflineBackendLoading(false);
      setOfflineBackendStatus("");
      setOfflineBackendError("");
      clearViGpuDisplay();
      detach?.();
    };
  }, [beginDpRoiInteraction, clearViGpuDisplay, ensureViGpuColormap, h5LocalFilesGranted, h5SourceAvailable, offline, qemLocalFiles, qemNeedsLocalFiles, qemSourceAvailable, qemUrls, requestCompareViLive, requestDpFrameLive, requireLocalH5Files]);
  // The virtual image's statistics and histogram inputs change with every image. They live in one
  // store that the stats bar and the histogram read, so a new image re-renders those two only.
  const viDisplayStore = React.useMemo(() => new ValueStore<ViDisplayValues>({
    stats: [], dataMin: 0, dataMax: 1, histogramData: null, histogramBins: null,
  }), []);
  const setViStats = React.useCallback((stats: number[]) => viDisplayStore.update({ stats }), [viDisplayStore]);
  const setViDataMin = React.useCallback((dataMin: number) => viDisplayStore.update({ dataMin }), [viDisplayStore]);
  const setViDataMax = React.useCallback((dataMax: number) => viDisplayStore.update({ dataMax }), [viDisplayStore]);
  const setViHistogramData = React.useCallback((histogramData: Float32Array | null) => viDisplayStore.update({ histogramData }), [viDisplayStore]);
  const setViHistogramBins = React.useCallback((histogramBins: Float32Array | null) => viDisplayStore.update({ histogramBins }), [viDisplayStore]);
  const [showFft, setShowFft] = useModelState<boolean>("show_fft");
  // 11-16: the FFT is an inset over the image by default (drag it around); docking it makes the third panel.
  const [fftPlacement, setFftPlacement] = React.useState<"inset" | "panel">("inset");
  const [fftInsetBox, setFftInsetBox] = React.useState<FftInsetBox>({ x: 0.68, y: 0.02 });
  const fftDocked = showFft && fftPlacement === "panel";
  const [fftWindow, setFftWindow] = useModelState<boolean>("fft_window");
  const [showControls] = useModelState<boolean>("show_controls");
  const [controlsCollapsed] = useModelState<boolean>("controls_collapsed");
  const controlsVisible = showControls && !controlsCollapsed;
  const panelChromeVisible = controlsVisible;
  const [showStats] = useModelState<boolean>("show_stats");
  const [showScaleBar] = useModelState<boolean>("show_scale_bar");
  const [mobileDpOptionsOpen, setMobileDpOptionsOpen] = React.useState(false);
  const [mobileViOptionsOpen, setMobileViOptionsOpen] = React.useState(false);
  const [mobileFftOptionsOpen, setMobileFftOptionsOpen] = React.useState(false);
  const [compareReorderMode, setCompareReorderMode] = React.useState(false);
  const [compareDraggingFrame, setCompareDraggingFrame] = React.useState<number | null>(null);
  const [comparePendingMoveFrame, setComparePendingMoveFrame] = React.useState<number | null>(null);
  const [panelWidthPx] = useModelState<number>("panel_width_px");
  const [dpPanelWidthPx, setDpPanelWidthPx] = useModelState<number>("dp_panel_width_px");
  const [viPanelWidthPx, setViPanelWidthPx] = useModelState<number>("vi_panel_width_px");
  const [syncResize] = useModelState<boolean>("sync_resize");
  const [compareGridWidthPx, setCompareGridWidthPx] = useModelState<number>("compare_grid_width_px");
  const [compareGridPreviewWidth, setCompareGridPreviewWidth] = React.useState<number | null>(null);
  const compareGridResizeCleanupRef = React.useRef<(() => void) | null>(null);
  const [compareHiddenMenuAnchor, setCompareHiddenMenuAnchor] = React.useState<HTMLElement | null>(null);

  const compareMode = !showingLivePreview && viewMode === "multiple" && (streamSourceIds.length ? keptFrames : nFrames) > 1;
  const viProductSourceOptions = React.useMemo(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    const add = (source: string) => {
      if (source === "Direct" && !directVisible) return;
      if (!["DPC_row", "DPC_col", "iDPC", "Direct", "COM_row", "COM_col", "DPC"].includes(source) || seen.has(source)) return;
      seen.add(source);
      out.push(source);
    };
    if (!preview?.visitPath) {
      (Array.isArray(viProductLabels) ? viProductLabels : []).forEach(add);
    }
    if (preview?.mode === "Direct" || viSource === "Direct") add("Direct");
    preview?.images.forEach(add);
    if (liveRowImage && !preview?.visitPath) add(liveRowImage.name);
    if (webgpuDpcReady && !preview?.visitPath) {
      add("DPC_row");
      add("DPC_col");
      add("iDPC");
    }
    return out;
  }, [directVisible, viProductLabels, webgpuDpcReady, preview, liveRowImage, viSource]);
  const selectedViSource = React.useMemo(() => {
    return viSource === "roi" || viProductSourceOptions.includes(viSource) ? viSource : "roi";
  }, [viProductSourceOptions, viSource]);
  // Explicit choices keep their labels when a newer fit changes the reference disk.
  const namedPreset = !offline && (liveDetectorView ? liveDetectorView.preset : storedDetectorPreset) || null;
  const matchingPreset = roiCenterRow === brightFieldCenterRowPx && roiCenterCol === brightFieldCenterColPx
    ? detectorPreset(roiMode, roiRadiusInner, roiRadius, brightFieldRadiusPx,
        Math.min(roiCenterRow + 0.5, detRows - roiCenterRow - 0.5, roiCenterCol + 0.5, detCols - roiCenterCol - 0.5)) : null;
  const selectedPreset = selectedViSource === "roi" && roiActive
    ? isHoverPreset(namedPreset) ? namedPreset : matchingPreset : null;
  const hoveringSelected = hoverSource === selectedPreset;
  const hoverPreset = !offline && !compareMode && !preview?.frozen && !hoveringSelected && isHoverPreset(hoverSource)
    ? hoverSource : null;
  const hoverPresetImage = usePresetPreview(
    model, hoverPreset, preview?.scan, frameIdx, streamSourceIds[frameIdx] ?? "", shapeRows, shapeCols, detRows, detCols);
  const hoverProduct = compareMode || requestedHoverProduct === selectedViSource ? null : requestedHoverProduct;
  const retainedHoverProduct = React.useMemo(() => hoverProduct && !streaming
    ? viProductFrameView(model, shapeRows, shapeCols, hoverProduct) : null,
    [hoverProduct, streaming, model, frameIdx, shapeRows, shapeCols, viProductLabels,
      viProductMapFrames, viProductMapsBytes, viProductStreamedLabels, streamedProductsVersion]);
  const shownHoverProduct = hoverProduct && (retainedHoverProduct || liveRowImage?.name === hoverProduct)
    ? hoverProduct : null;
  const activeViSource = shownHoverProduct ?? (hoverPresetImage ? "roi" : selectedViSource);
  const hoverLabel = hoverPresetImage ? hoverPreset?.toUpperCase() : undefined;
  const directPending = !compareMode && Boolean((preview?.completedGeneration || preview?.waitingForDirectStripes)
    && activeViSource === "Direct" && liveRowImage?.name !== "Direct");
  const directFallbackLabel = preview?.completedDirectFailed ? "ROI · Direct unavailable" : "ROI · Direct pending";
  const imageSourceLabel = hoverLabel ?? (directPending ? directFallbackLabel : viSourceLabel(activeViSource));
  const previewEvents = (source: string) => ({
    onPointerEnter: (event: React.PointerEvent<HTMLButtonElement>) => {
      if (!embedded && event.pointerType === "mouse" && !event.buttons) previewHover.show(source);
    },
    "data-preview-source": source,
    onPointerLeave: (event: React.PointerEvent<HTMLButtonElement>) => {
      if (event.pointerType === "mouse") previewHover.leave(source, event.currentTarget.parentElement, event.relatedTarget);
    },
    onFocus: (event: React.FocusEvent<HTMLButtonElement>) => {
      if (!embedded && event.currentTarget.matches(":focus-visible")) previewHover.show(source);
    },
    onBlur: () => previewHover.clear(source),
  });
  // Flip per phase image (2026-11-18, the operator): for DPC it chooses the other 180° branch of the least-curl rotation
  // (rotating by theta + 180 gives the negative phase), for Direct the displayed contrast; each image keeps its own.
  const [flipBySource, setFlipBySource] = React.useState<Record<string, boolean>>({});
  const flipPhaseContrast = Boolean(flipBySource[activeViSource]);
  // The Flip switch belongs to the image the user clicked, not one hovered: a hovered image's switch cannot be reached
  // (the pointer leaves the button to get to it) and its row came and went under the buttons (11-18).
  const flipSource = selectedViSource;
  const flipChosen = Boolean(flipBySource[flipSource]);
  const setFlipPhaseContrast = React.useCallback((on: boolean) =>
    setFlipBySource(previous => ({ ...previous, [flipSource]: on })), [flipSource]);
  const canFlipPhaseContrast = (flipSource === "Direct" || flipSource === "DPC" || flipSource === "iDPC")
    && !compareMode;
  const dpcSource = flipSource === "DPC" || flipSource === "iDPC";
  const [dpcRotationDeg, setDpcRotationDeg] = React.useState<number | null>(null);
  const previewRotation = preview?.dpcRotationDeg;
  React.useEffect(() => {
    if (typeof previewRotation === "number" && Number.isFinite(previewRotation)) setDpcRotationDeg(previewRotation);
  }, [previewRotation]);
  const shownDpcRotation = dpcRotationDeg == null ? null : (dpcRotationDeg + (flipChosen ? 180 : 0)) % 360;
  // the image shown (a hovered one too) is drawn with its own flip
  const reversePhaseLut = (activeViSource === "Direct" || activeViSource === "DPC" || activeViSource === "iDPC")
    && !compareMode && flipPhaseContrast;
  const viDisplayLut = React.useMemo(() => {
    const lut = COLORMAPS[viColormap] || COLORMAPS.inferno;
    return reversePhaseLut ? reverseLut(lut) : lut;
  }, [viColormap, reversePhaseLut]);
  const viDisplayLutKey = reversePhaseLut ? `${viColormap}:reversed` : viColormap;
  const hasViProductSources = viProductSourceOptions.length > 0;
  const roiVirtualDetectorActive = activeViSource === "roi";
  // A browser-computed image shows until the trait it was published over changes, so a newer
  // kernel image supersedes it without a mirroring effect and its extra render.
  const virtualImageBytesRef = React.useRef(virtualImageBytes);
  virtualImageBytesRef.current = virtualImageBytes;
  const publishVirtualImageBytes = React.useCallback((bytes: DataView) => {
    setFrontendVirtualImage({ bytes, over: virtualImageBytesRef.current ?? null });
    setVirtualImageBytes(bytes);
  }, [setVirtualImageBytes]);
  const frontendVirtualImageBytes = frontendVirtualImage && frontendVirtualImage.over === (virtualImageBytes ?? null)
    ? frontendVirtualImage.bytes : null;
  const compareAllGroups = String(compareGroupMode || "paged") === "all";
  const activeComparePageCount = Math.max(1, Math.round(Number(comparePageCount || 1)));
  const activeComparePageIdx = Math.max(0, Math.min(activeComparePageCount - 1, Math.round(Number(comparePageIdx || 0))));
  const comparePageStatus = compareAllGroups ? "All groups" : `${activeComparePageIdx + 1}/${activeComparePageCount}`;
  const displayedCompareVirtualImageBytes = React.useMemo(() => {
    if (activeViSource === "roi") return streamCompareImages ?? compareVirtualImageBytes;
    const indices = Array.isArray(comparePanelIndices) ? comparePanelIndices : [];
    return viProductStackForIndices(model, indices, shapeRows, shapeCols) ?? compareVirtualImageBytes;
  }, [
    activeViSource,
    comparePanelIndices,
    compareVirtualImageBytes,
    streamCompareImages,
    model,
    shapeCols,
    shapeRows,
    viProductLabels,
    viProductMapFrames,
    viProductMapsBytes,
    viProductStreamedLabels,
    streamedProductsVersion,
  ]);
  const receivedVirtualImageBytes = React.useMemo(() => {
    if (liveImage) return liveImage;
    if (restoringLive) return null;
    // Multiple-mode streaming sends the current image stack, while the single
    // image trait can still contain its initial NaN placeholder. FFT and line
    // profiles must read the selected displayed panel, including live patches.
    const panel = compareMode ? comparisonImageView(
      displayedCompareVirtualImageBytes, comparePanelIndices, frameIdx, shapeRows, shapeCols,
    ) : null;
    const roiBytes = panel ?? frontendVirtualImageBytes ?? virtualImageBytes;
    const image = activeViSource === "roi" ? roiBytes
      : viProductFrameView(model, shapeRows, shapeCols, activeViSource) ?? roiBytes;
    return blankUnvisited(image, unvisited, shapeRows, shapeCols);
  }, [
    unvisited,
    liveImage,
    restoringLive,
    activeViSource,
    compareMode,
    comparePanelIndices,
    displayedCompareVirtualImageBytes,
    frontendVirtualImageBytes,
    frameIdx,
    model,
    shapeCols,
    shapeRows,
    viProductLabels,
    viProductMapFrames,
    viProductMapsBytes,
    viProductStreamedLabels,
    streamedProductsVersion,
    virtualImageBytes,
  ]);
  // Embedded in a host panel, a scan arriving is drawn over the last image of its kind (the detector image of this
  // detector, DPC, the Direct phase) and shape, as Velox does: positions not measured yet show the last scan's,
  // never black. The live preview's rows already keep what was under them. A notebook viewer draws NaN as before.
  const paintOver = React.useMemo(() => createPaintOver(), []);
  const displayedVirtualImageBytes = React.useMemo(() => {
    if (restoringLive) return null;
    if (hoverPresetImage && preview) return hoverPresetImage;
    if (hoverPresetImage || retainedHoverProduct) {
      return blankUnvisited(hoverPresetImage ?? retainedHoverProduct, unvisited, shapeRows, shapeCols);
    }
    if (liveImage || compareMode) return receivedVirtualImageBytes;
    const kind = activeViSource === "roi"
      ? `roi:${roiMode}:${storedRoiRadius}:${storedRoiRadiusInner}:${roiWidth}:${roiHeight}:${detRows}x${detCols}`
      : `${activeViSource}:${detRows}x${detCols}`;
    // unvisited positions stay blank: painting over would fill them with the scan before
    return blankUnvisited(paintedOver(Boolean(embedded), paintOver, kind, shapeRows, shapeCols, receivedVirtualImageBytes),
                          unvisited, shapeRows, shapeCols);
  }, [unvisited, activeViSource, compareMode, detCols, detRows, embedded, hoverPresetImage, liveImage, paintOver, receivedVirtualImageBytes, restoringLive, retainedHoverProduct,
      roiHeight, roiMode, roiWidth, shapeCols, shapeRows, storedRoiRadius, storedRoiRadiusInner]);
  // The image in view at full resolution when it is k x the scan grid: the live Direct preview, or attach()'s
  // image of the shown scan. Hover, profile and FFT keep reading the scan-grid image above.
  // Details already received, by source and scan name, so playback and the dataset slider go straight to a scan's
  // full-resolution image. A scan not received yet keeps the last image until the kernel answers (it always does:
  // that scan's image or an empty detail), so a step never flashes the scan-grid image at 1x first.
  const viDetailCacheRef = React.useRef<Map<string, UpsampledImage>>(new Map());
  const viDetailHeldRef = React.useRef<{ shape: string; image: UpsampledImage } | null>(null);
  const viDetailReceived = React.useMemo<UpsampledImage | null>(() => {
    if (compareMode || hoverPresetImage || restoringLive) return null;
    if (streaming) return liveDetail;
    const cache = viDetailCacheRef.current;
    const detail = viDetailState;
    const shape = `${activeViSource}|${shapeRows}x${shapeCols}`;
    const scanKey = (frame: number) => `${shape}|${frame}|${frameNames?.[frame] ?? ""}`;
    const valid = Boolean(detail?.image && detail.factor && detail.factor >= 2 && detail.label === activeViSource
      && detail.rows === shapeRows * detail.factor && detail.cols === shapeCols * detail.factor
      && detail.image.byteLength === detail.rows * detail.cols * 4);
    if (valid && detail?.image && detail.frame !== undefined && !cache.has(scanKey(detail.frame))) {
      cache.set(scanKey(detail.frame), {
        data: new Float32Array(detail.image.buffer.slice(detail.image.byteOffset,
                                                         detail.image.byteOffset + detail.image.byteLength)),
        factor: detail.factor!, rows: detail.rows!, cols: detail.cols! });
      while (cache.size > 12) cache.delete(cache.keys().next().value as string);
    }
    if (!valid) viDetailHeldRef.current = null;                // no full-resolution image for this scan
    const wanted = cache.get(scanKey(frameIdx));
    if (wanted) {
      viDetailHeldRef.current = { shape, image: wanted };
      return wanted;
    }
    const held = viDetailHeldRef.current;
    return held && held.shape === shape && valid ? held.image : null;
  }, [activeViSource, compareMode, frameIdx, frameNames, hoverPresetImage, liveDetail, restoringLive, shapeCols, shapeRows, streaming, viDetailState]);
  const viDetail = React.useMemo(() => blankUnvisitedDetail(viDetailReceived, unvisited, shapeRows, shapeCols),
                                 [viDetailReceived, unvisited, shapeRows, shapeCols]);
  const viFactor = viDetail?.factor ?? 1;
  const comparePageButtonItems = React.useMemo<(number | "gap")[]>(() => {
    if (activeComparePageCount <= 8) {
      return Array.from({ length: activeComparePageCount }, (_, idx) => idx);
    }
    const pages = Array.from(new Set([
      0,
      activeComparePageIdx - 1,
      activeComparePageIdx,
      activeComparePageIdx + 1,
      activeComparePageCount - 1,
    ].filter((idx) => idx >= 0 && idx < activeComparePageCount))).sort((a, b) => a - b);
    const items: (number | "gap")[] = [];
    pages.forEach((page, idx) => {
      if (idx > 0 && page - pages[idx - 1] > 1) items.push("gap");
      items.push(page);
    });
    return items;
  }, [activeComparePageCount, activeComparePageIdx]);
  const frameSliderAriaLabel = `Show4DSTEM ${frameDimLabel.toLowerCase()}`;
  // Unless a width was chosen, the scan grid fills the space beside the diffraction pattern
  // (and the FFT) instead of wrapping below it.
  // Panels shrink to stay side by side (DP | VI | FFT) instead of wrapping below each other;
  // never below SIDE_BY_SIDE_MIN (then they wrap); phones (viewport < 700 px) stack by media query.
  // A callback ref: the row appears only once data arrives (a streaming viewer mounts while waiting).
  const [mainRowNode, mainRowRef] = React.useState<HTMLDivElement | null>(null);
  const [mainRowWidth, setMainRowWidth] = React.useState(0);
  const [viewportHeight, setViewportHeight] = React.useState(() => (typeof window !== "undefined" ? window.innerHeight : 900));
  React.useLayoutEffect(() => {
    if (!mainRowNode || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => setMainRowWidth(Math.floor(entry.contentRect.width)));
    observer.observe(mainRowNode);
    return () => observer.disconnect();
  }, [mainRowNode]);
  React.useEffect(() => {
    if (typeof window === "undefined") return;
    const onResize = () => setViewportHeight(window.innerHeight || 900);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  const { sideBySideLimit, fittedDpWidth, sharedImageRoom } = React.useMemo(
    () => computeRowColumnMetrics({
      mainRowWidth,
      dpPreferredWidth: dpPanelWidthPx || panelWidthPx || DP_DEFAULT_SIZE,
      fftDocked,
      panelGap,
      defaultSize: CANVAS_SIZE,
      minSize: SIDE_BY_SIDE_MIN,
    }),
    [mainRowWidth, dpPanelWidthPx, panelWidthPx, fftDocked, panelGap],
  );
  const compareGridFit = mainRowWidth > 0
    ? Math.max(SIDE_BY_SIDE_MIN, mainRowWidth - fittedDpWidth * (fftDocked ? 2 : 1) - panelGap * (fftDocked ? 2 : 1))
    : COMPARE_GRID_DEFAULT_WIDTH;
  const compareGridWidth = compareGridPreviewWidth ?? (compareGridWidthPx > 0 ? compareGridWidthPx : compareGridFit);
  React.useEffect(() => {
    if (!compareMode || compareAllGroups) {
      setCompareReorderMode(false);
      setCompareDraggingFrame(null);
      setComparePendingMoveFrame(null);
      setCompareGridPreviewWidth(null);
      compareGridResizeCleanupRef.current?.();
    }
  }, [compareAllGroups, compareMode]);
  const compareHiddenCount = React.useMemo(() => {
    const seen = new Set<number>();
    (compareHiddenPanels || []).forEach((idx) => {
      if (Number.isInteger(idx) && idx >= 0 && idx < nFrames) seen.add(idx);
    });
    return seen.size;
  }, [compareHiddenPanels, nFrames]);
  const normalizedCompareOrder = React.useCallback(() => {
    const natural = Array.from({ length: Math.max(0, nFrames) }, (_, idx) => idx);
    const order = Array.isArray(comparePanelOrder) ? comparePanelOrder : [];
    if (order.length !== nFrames) return natural;
    const seen = new Set<number>();
    for (const idx of order) {
      if (!Number.isInteger(idx) || idx < 0 || idx >= nFrames || seen.has(idx)) return natural;
      seen.add(idx);
    }
    return [...order];
  }, [comparePanelOrder, nFrames]);
  // The merged histogram sums the bins of the shown panels, so it needs their set, not their order.
  const visibleCompareHistogramFrames = React.useMemo(() => {
    const hidden = new Set(compareHiddenPanels || []);
    return [...new Set(comparePanelIndices || [])].filter((idx) => !hidden.has(idx));
  }, [compareHiddenPanels, comparePanelIndices]);
  const requestComparePage = React.useCallback((page: number) => {
    const next = Math.max(0, Math.min(activeComparePageCount - 1, Math.round(Number(page) || 0)));
    if (next === activeComparePageIdx) return;
    setComparePageIdx(next);
  }, [activeComparePageCount, activeComparePageIdx, setComparePageIdx]);
  const comparePanelLabel = React.useCallback((idx: number) => {
    return frameLabels && frameLabels.length > idx && frameLabels[idx]
      ? frameLabels[idx]
      : `${frameDimLabel} ${idx + 1}`;
  }, [frameDimLabel, frameLabels]);
  const compareHiddenPanelItems = React.useMemo(() => {
    const hidden = new Set<number>(
      (compareHiddenPanels || []).filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < nFrames),
    );
    return normalizedCompareOrder()
      .filter((idx) => hidden.has(idx))
      .map((idx) => ({ idx, label: comparePanelLabel(idx) }));
  }, [compareHiddenPanels, comparePanelLabel, nFrames, normalizedCompareOrder]);
  const moveCompareFrame = React.useCallback((dragFrame: number, targetFrame: number) => {
    if (!Number.isInteger(dragFrame) || !Number.isInteger(targetFrame) || dragFrame === targetFrame) return;
    const order = normalizedCompareOrder();
    if (!order.includes(dragFrame) || !order.includes(targetFrame)) return;
    const next = order.filter((idx) => idx !== dragFrame);
    const targetPos = next.indexOf(targetFrame);
    next.splice(targetPos < 0 ? next.length : targetPos, 0, dragFrame);
    setComparePanelOrder(next);
    setFramePlaying(false);
  }, [normalizedCompareOrder, setComparePanelOrder, setFramePlaying]);
  const toggleCompareStar = React.useCallback((frame: number) => {
    if (!Number.isInteger(frame) || frame < 0 || frame >= nFrames) return;
    const next = new Set<number>((compareStarredPanels || []).filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < nFrames));
    if (next.has(frame)) next.delete(frame);
    else next.add(frame);
    setCompareStarredPanels([...next].sort((a, b) => a - b));
  }, [compareStarredPanels, nFrames, setCompareStarredPanels]);
  const showCompareFrame = React.useCallback((frame: number) => {
    if (!Number.isInteger(frame) || frame < 0 || frame >= nFrames) return;
    const next = (compareHiddenPanels || [])
      .filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < nFrames && idx !== frame);
    setCompareHiddenPanels([...new Set(next)].sort((a, b) => a - b));
    setCompareHiddenMenuAnchor(null);
  }, [compareHiddenPanels, nFrames, setCompareHiddenPanels]);
  const hideCompareFrame = React.useCallback((frame: number) => {
    if (!Number.isInteger(frame) || frame < 0 || frame >= nFrames) return;
    const next = new Set<number>((compareHiddenPanels || []).filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < nFrames));
    if (next.size >= Math.max(0, nFrames - 1) && !next.has(frame)) return;
    next.add(frame);
    if (next.size < nFrames) setCompareHiddenPanels([...next].sort((a, b) => a - b));
    if (comparePendingMoveFrame === frame) setComparePendingMoveFrame(null);
  }, [compareHiddenPanels, comparePendingMoveFrame, nFrames, setCompareHiddenPanels]);
  const resetComparePanelState = React.useCallback(() => {
    setComparePanelOrder([]);
    setCompareHiddenPanels([]);
    setCompareStarredPanels([]);
    setCompareGroupMode("paged");
    setComparePageIdx(0);
    setComparePendingMoveFrame(null);
    setCompareDraggingFrame(null);
    setCompareHiddenMenuAnchor(null);
  }, [setCompareGroupMode, setCompareHiddenPanels, setComparePageIdx, setComparePanelOrder, setCompareStarredPanels]);

  // ROI FFT state (VI ROI crops virtual image for FFT)
  // Reset by every new virtual image while the FFT is off; an unchanged null must not re-render the widget.
  const [fftCropDims, setFftCropDims] = useChangedState<{ cropWidth: number; cropHeight: number; fftWidth: number; fftHeight: number } | null>(null);
  const roiFftActive = showFft && viRoiMode !== "off";

  // Canvas resize state
  const initialCanvasSize = panelWidthPx > 0 ? panelWidthPx : CANVAS_SIZE;
  const [canvasSize, setCanvasSize] = React.useState(dpPanelWidthPx || panelWidthPx || DP_DEFAULT_SIZE);
  const [viCanvasSize, setViCanvasSize] = React.useState(viPanelWidthPx || initialCanvasSize);
  React.useEffect(() => {
    setCanvasSize(fittedDpWidth);
  }, [fittedDpWidth]);
  React.useEffect(() => {
    // Keep unconfigured initial desktop loads bounded vertically so VI controls, histogram,
    // and resize grip stay visible above the fold inside a 900 px viewport.
    const cap = viPanelWidthPx || panelWidthPx;
    setViCanvasSize(computeViCanvasSizePx({
      cap,
      sharedImageRoom,
      mainRowWidth,
      syncResize,
      liveStream,
      shapeRows,
      shapeCols,
      viewportHeight,
      defaultSize: CANVAS_SIZE,
      minSize: SIDE_BY_SIDE_MIN,
      dpDefaultSize: DP_DEFAULT_SIZE,
    }));
  }, [viPanelWidthPx, panelWidthPx, mainRowWidth, sharedImageRoom, syncResize, liveStream, shapeRows, shapeCols, viewportHeight]);
  const [isResizingCanvas, setIsResizingCanvas] = React.useState(false);
  const [resizeCanvasStart, setResizeCanvasStart] = React.useState<{
    x: number; y: number; size: number; minSize: number; maxSize: number; panel: "dp" | "vi";
  } | null>(null);

  // Export
  const [dpExportAnchor, setDpExportAnchor] = React.useState<HTMLElement | null>(null);
  const [dpMoreAnchor, setDpMoreAnchor] = React.useState<HTMLElement | null>(null);
  const [directCalOpen, setDirectCalOpen] = React.useState(false);
  const [, setExportRequest] = useModelState<string>("export_request");
  const [exportStatus] = useModelState<string>("export_status");
  const [exportEnabled] = useModelState<boolean>("export_enabled");
  const [exportPayload] = useModelState<DataView>("export_payload");
  const [exportPayloadId] = useModelState<string>("export_payload_id");
  const [exportPayloadFilename] = useModelState<string>("export_filename");
  const [htmlExportBusy, setHtmlExportBusy] = React.useState(false);
  const [localHtmlExportStatus, setLocalHtmlExportStatus] = React.useState("");
  const pendingHtmlExportRef = React.useRef<PendingSave | null>(null);
  React.useEffect(() => {
    if (!exportStatus) return;
    const preparing = exportStatus.startsWith("Preparing ") || exportStatus.startsWith("Exporting ");
    if (preparing) {
      setHtmlExportBusy(true);
    } else if (!pendingHtmlExportRef.current) {
      setHtmlExportBusy(false);
    }
  }, [exportStatus]);
  const requestDirect = React.useCallback((options?: {
    manualAberrations?: boolean;
    closeMenu?: boolean;
    c10Nm?: number;
    c12Nm?: number;
    phi12Deg?: number;
    rotationDeg?: number;
  }) => {
    const nTrials = Math.max(0, Math.round(Number(directTrials ?? 200)));
    const manualAberrations = Boolean(options?.manualAberrations);
    const c10Nm = Number(options?.c10Nm ?? directC10Nm ?? 0);
    const c12Nm = Number(options?.c12Nm ?? directC12Nm ?? 0);
    const phi12Deg = Number(options?.phi12Deg ?? directPhi12Deg ?? 0);
    const rotationDeg = Number(options?.rotationDeg ?? directRotationDeg ?? 0);
    const payload = JSON.stringify({
      id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      action: "direct_phase",
      trials: nTrials,
      tilt: directTilt !== false,
      refinement: directRefinement ?? null,
      lock_C10: Boolean(directLockC10),
      lock_C12: Boolean(directLockC12),
      lock_aberrations: manualAberrations,
      ...(manualAberrations ? {
        aberrations: { C10_nm: c10Nm, C12_nm: c12Nm, phi12_deg: phi12Deg },
        scan_detector_rotation_deg: rotationDeg,
      } : {}),
    });
    if (options?.closeMenu !== false) setDpMoreAnchor(null);
    setDirectRequest(payload);
  }, [
    setDirectRequest,
    directC10Nm,
    directC12Nm,
    directLockC10,
    directLockC12,
    directTrials,
    directPhi12Deg,
    directRefinement,
    directRotationDeg,
    directTilt,
  ]);
  const requestDirectManualReconstruct = React.useCallback((values?: {
    c10Nm?: number;
    c12Nm?: number;
    phi12Deg?: number;
    rotationDeg?: number;
  }) => {
    requestDirect({
      manualAberrations: true,
      closeMenu: false,
      ...values,
    });
  }, [requestDirect]);
  const downloadDirectCalibration = React.useCallback(() => {
    const text = String(directCalibrationJson || "").trim();
    if (!text) return;
    const filename = String(directCalibrationFilename || "").trim() || "show4dstem_direct_calibration.json";
    downloadBlob(new Blob([text], { type: "application/json;charset=utf-8" }), filename);
    setDpMoreAnchor(null);
  }, [directCalibrationFilename, directCalibrationJson]);
  const reportDatasetCount = React.useCallback((datasetScope: HtmlDatasetScope) => {
    const hidden = new Set((compareHiddenPanels || []).filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < nFrames));
    const unhidden = Math.max(1, nFrames - hidden.size);
    if (datasetScope === "all") return Math.max(1, nFrames);
    if (datasetScope === "starred") {
      return (compareStarredPanels || []).filter((idx) => Number.isInteger(idx) && idx >= 0 && idx < nFrames && !hidden.has(idx)).length;
    }
    if (datasetScope === "current_page") {
      const pageSize = Math.max(1, Math.round(Number(compareMaxPanels || comparePanelCount || unhidden || 1)));
      const start = Math.max(0, Math.round(Number(comparePageIdx || 0))) * pageSize;
      return normalizedCompareOrder()
        .slice(start, start + pageSize)
        .filter((idx) => !hidden.has(idx)).length;
    }
    return unhidden;
  }, [compareHiddenPanels, compareMaxPanels, comparePageIdx, comparePanelCount, compareStarredPanels, nFrames, normalizedCompareOrder]);

  // A static report embeds one RGB image per preset (BF, ABF, ADF, HAADF) per
  // dataset at the binned scan size; the interactive menu sizes its presets itself.
  const estimateReportHtmlSize = React.useCallback((scanBin: number, datasetScope: HtmlDatasetScope) => {
    const binnedScanRows = Math.max(1, Math.floor(shapeRows / scanBin));
    const binnedScanCols = Math.max(1, Math.floor(shapeCols / scanBin));
    const datasetCount = reportDatasetCount(datasetScope);
    const presetCount = 4;
    const rgbBytes = datasetCount * presetCount * binnedScanRows * binnedScanCols * 3;
    return formatEstimatedHtmlSize(rgbBytes);
  }, [reportDatasetCount, shapeCols, shapeRows]);

  const handleHtmlExportSelectLatest = async (
    exportKind: HtmlExportKind,
    dtype: string,
    detectorBin: number,
    scanBin: number,
    datasetScope: HtmlDatasetScope = "unhidden",
  ) => {
    setDpExportAnchor(null);
    if (!["uint8", "uint16"].includes(dtype) || ![1, 2, 4, 8].includes(detectorBin) || ![1, 2, 4, 8].includes(scanBin)) return;
    if (detRows % detectorBin !== 0 || detCols % detectorBin !== 0 || shapeRows % scanBin !== 0 || shapeCols % scanBin !== 0) return;
    const filename = makeHtmlExportFilename(
      title,
      nFrames,
      shapeRows,
      shapeCols,
      detRows,
      detCols,
      dtype,
      detectorBin,
      scanBin,
      exportKind,
      datasetScope,
    );
    const id = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    setHtmlExportBusy(true);
    setLocalHtmlExportStatus("Choose export location...");
    const handle = await pickSaveHandle(filename, HTML_PICKER_TYPE, setHtmlExportBusy, setLocalHtmlExportStatus);
    if (handle === undefined) return;
    pendingHtmlExportRef.current = { id, filename, handle };
    setLocalHtmlExportStatus(`Preparing ${filename}...`);
    setExportRequest(JSON.stringify({
      export_kind: exportKind,
      dtype,
      detector_bin: detectorBin,
      scan_bin: scanBin,
      dataset_scope: datasetScope,
      id,
      filename,
      download: true,
    }));
  };

  const reportScanBin = React.useMemo(() => (
    [4, 2, 1].find((bin) => shapeRows % bin === 0 && shapeCols % bin === 0) || 1
  ), [shapeCols, shapeRows]);
  const detailedReportScanBin = React.useMemo(() => (
    [2, 1].find((bin) => shapeRows % bin === 0 && shapeCols % bin === 0) || 1
  ), [shapeCols, shapeRows]);
  const reportDetectorBin = React.useMemo(() => (
    [8, 4, 2, 1].find((bin) => detRows % bin === 0 && detCols % bin === 0) || 1
  ), [detCols, detRows]);
  const interactiveHtmlPresets = React.useMemo<HtmlInteractivePreset[]>(() => {
    const desired: Array<Omit<HtmlInteractivePreset, "estimatedBytes">> = [
      { label: "Tiny preview", dtype: "uint8", scanBin: 8, detectorBin: 8 },
      { label: "Small preview", dtype: "uint8", scanBin: 4, detectorBin: 8 },
      { label: "Compact", dtype: "uint8", scanBin: 4, detectorBin: 4 },
      { label: "Balanced", dtype: "uint8", scanBin: 2, detectorBin: 4 },
      { label: "Detector detail", dtype: "uint8", scanBin: 1, detectorBin: 8 },
      { label: "Detailed", dtype: "uint8", scanBin: 2, detectorBin: 2 },
      { label: "Fine detector", dtype: "uint8", scanBin: 1, detectorBin: 2 },
      { label: "Full uint8", dtype: "uint8", scanBin: 1, detectorBin: 1 },
      { label: "Exact raw", dtype: "uint16", scanBin: 1, detectorBin: 1 },
    ];
    const out: HtmlInteractivePreset[] = [];
    const seen = new Set<string>();
    const add = (preset: Omit<HtmlInteractivePreset, "estimatedBytes">) => {
      if (![1, 2, 4, 8].includes(preset.scanBin) || ![1, 2, 4, 8].includes(preset.detectorBin)) return;
      if (shapeRows % preset.scanBin !== 0 || shapeCols % preset.scanBin !== 0) return;
      if (detRows % preset.detectorBin !== 0 || detCols % preset.detectorBin !== 0) return;
      const key = `${preset.dtype}:${preset.scanBin}:${preset.detectorBin}`;
      if (seen.has(key)) return;
      seen.add(key);
      out.push({
        ...preset,
        estimatedBytes: estimateInteractiveHtmlBytes(
          nFrames,
          shapeRows,
          shapeCols,
          detRows,
          detCols,
          preset.dtype,
          preset.detectorBin,
          preset.scanBin,
        ),
      });
    };
    desired.forEach(add);
    if (out.length < 9) {
      const fallback: Array<Omit<HtmlInteractivePreset, "estimatedBytes">> = [];
      (["uint8", "uint16"] as HtmlExportDtype[]).forEach((dtype) => {
        [8, 4, 2, 1].forEach((scanBin) => {
          [8, 4, 2, 1].forEach((detectorBin) => {
            fallback.push({
              label: dtype === "uint16" ? "16-bit option" : "8-bit option",
              dtype,
              scanBin,
              detectorBin,
            });
          });
        });
      });
      fallback
        .map((preset) => ({
          ...preset,
          estimatedBytes: estimateInteractiveHtmlBytes(
            nFrames,
            shapeRows,
            shapeCols,
            detRows,
            detCols,
            preset.dtype,
            preset.detectorBin,
            preset.scanBin,
          ),
        }))
        .sort((a, b) => a.estimatedBytes - b.estimatedBytes)
        .forEach((preset) => {
          if (out.length < 9) add(preset);
        });
    }
    return out.sort((a, b) => a.estimatedBytes - b.estimatedBytes);
  }, [detCols, detRows, nFrames, shapeCols, shapeRows]);
  const starredReportCount = reportDatasetCount("starred");
  const currentPageReportCount = reportDatasetCount("current_page");

  useSaveExportPayload(pendingHtmlExportRef, exportPayload, exportPayloadId, exportPayloadFilename, setExportRequest, setHtmlExportBusy, setLocalHtmlExportStatus);

  // Cursor readout state
  const [cursorInfo, commitCursorInfo] = React.useState<{ row: number; col: number; value: number; panel: string } | null>(null);
  const pendingCursorInfoRef = React.useRef<typeof cursorInfo>(null);
  const cursorRafRef = React.useRef<number | null>(null);
  const setCursorInfo = React.useCallback((next: React.SetStateAction<typeof cursorInfo>) => {
    pendingCursorInfoRef.current = typeof next === "function" ? next(pendingCursorInfoRef.current) : next;
    if (cursorRafRef.current !== null) return;
    cursorRafRef.current = requestAnimationFrame(() => {
      cursorRafRef.current = null;
      const pending = pendingCursorInfoRef.current;
      commitCursorInfo(previous => previous === pending || (previous && pending &&
        previous.row === pending.row && previous.col === pending.col &&
        previous.value === pending.value && previous.panel === pending.panel) ? previous : pending);
    });
  }, []);
  React.useEffect(() => () => {
    if (cursorRafRef.current !== null) cancelAnimationFrame(cursorRafRef.current);
  }, []);

  // DP Line profile state
  const [profileActive, setProfileActive] = React.useState(false);
  // Cleared by every new diffraction pattern without a profile line; an unchanged null must not re-render the widget.
  const [profileData, setProfileData] = useChangedState<Float32Array | null>(null);
  const [profileHeight, setProfileHeight] = React.useState(76);
  const [isResizingProfile, setIsResizingProfile] = React.useState(false);
  const profileResizeStart = React.useRef<{ startY: number; startHeight: number } | null>(null);
  const profileCanvasRef = React.useRef<HTMLCanvasElement>(null);
  const profileBaseImageRef = React.useRef<ImageData | null>(null);
  const profileLayoutRef = React.useRef<ProfileLayout | null>(null);
  const profilePoints = profileLine || [];
  const dpClickStartRef = React.useRef<{ x: number; y: number } | null>(null);
  const [draggingDpProfileEndpoint, setDraggingDpProfileEndpoint] = React.useState<0 | 1 | null>(null);
  const [isDraggingDpProfileLine, setIsDraggingDpProfileLine] = React.useState(false);
  const [hoveredDpProfileEndpoint, setHoveredDpProfileEndpoint] = React.useState<0 | 1 | null>(null);
  const [isHoveringDpProfileLine, setIsHoveringDpProfileLine] = React.useState(false);
  const dpProfileDragStartRef = React.useRef<ProfileLineDrag | null>(null);
  const dpDragOffsetRef = React.useRef<{ dRow: number; dCol: number }>({ dRow: 0, dCol: 0 });

  // VI Line profile state
  const [viProfileActive, setViProfileActive] = React.useState(false);
  // Cleared by every new virtual image without a profile line; an unchanged null must not re-render the widget.
  const [viProfileData, setViProfileData] = useChangedState<Float32Array | null>(null);
  const [viProfilePoints, setViProfilePoints] = React.useState<Array<{ row: number; col: number }>>([]);
  const [viProfileHeight, setViProfileHeight] = React.useState(76);
  const [isResizingViProfile, setIsResizingViProfile] = React.useState(false);
  const viProfileResizeStart = React.useRef<{ startY: number; startHeight: number } | null>(null);
  const viProfileCanvasRef = React.useRef<HTMLCanvasElement>(null);
  const viProfileBaseImageRef = React.useRef<ImageData | null>(null);
  const viProfileLayoutRef = React.useRef<ProfileLayout | null>(null);

  const viClickStartRef = React.useRef<{ x: number; y: number } | null>(null);
  const [draggingViProfileEndpoint, setDraggingViProfileEndpoint] = React.useState<0 | 1 | null>(null);
  const [isDraggingViProfileLine, setIsDraggingViProfileLine] = React.useState(false);
  const [hoveredViProfileEndpoint, setHoveredViProfileEndpoint] = React.useState<0 | 1 | null>(null);
  const [isHoveringViProfileLine, setIsHoveringViProfileLine] = React.useState(false);
  const viProfileDragStartRef = React.useRef<ProfileLineDrag | null>(null);
  const viRoiDragOffsetRef = React.useRef<{ dRow: number; dCol: number }>({ dRow: 0, dCol: 0 });

  // Theme detection
  const { themeInfo, colors: themeColors } = useTheme();
  const roiColors = themeInfo.theme === "dark" ? DARK_ROI_COLORS : LIGHT_ROI_COLORS;
  const accentGreen = themeInfo.theme === "dark" ? "#0f0" : "#1a7a1a";

  // Themed typography: module-level font sizes in theme colors
  const themedTypography = React.useMemo(() => ({
    label: { ...typography.label, color: themeColors.textMuted },
    labelSmall: { ...typography.labelSmall, color: themeColors.textMuted },
    value: { ...typography.value, color: themeColors.textMuted },
    title: { ...typography.title, color: themeColors.accent },
  }), [themeColors]);

  // Compute VI canvas dimensions to respect aspect ratio of rectangular scans
  const [regionMapSize, setRegionMapSize] = React.useState<number | null>(null);
  const [pointTarget, setPointTarget] = React.useState(false);
  const [showCumulativeDose, setShowCumulativeDose] = React.useState(false);
  const setRegionMap = React.useCallback((size: number | null, point = false) => {
    setRegionMapSize(size);
    setPointTarget(point);
  }, []);
  const viGridLabel = virtualImageGridLabel(
    shapeRows, shapeCols, pointTarget ? null : regionMapSize, showingLivePreview && !!preview?.regional,
  );
  const showingPointDose = pointTarget || Boolean(doseFrame?.point);
  const viCanvasWidth = shapeRows > shapeCols ? Math.round(viCanvasSize * (shapeCols / shapeRows)) : viCanvasSize;
  const viCanvasHeight = shapeCols > shapeRows ? Math.round(viCanvasSize * (shapeRows / shapeCols)) : viCanvasSize;



  const usesViRoiDp = viRoiMode && viRoiMode !== "off" && viRoiDpBytes && viRoiDpBytes.byteLength > 0;
  const liveSelectedDp = Boolean(preview?.diffractionOnly && !usesViRoiDp
    && (!compareMode || compareDpMode === "selected") && preview.sourceId
    && preview.sourceId === streamSourceIds[chosenFrameIdx]
    && preview.detRows === detRows && preview.detCols === detCols);
  const pinnedVisitPattern = visitProbeKey && visitPattern?.row === localPosRow && visitPattern.col === localPosCol
    && visitPattern.dp.byteLength === detRows * detCols * 4 ? visitPattern : null;
  const liveDp = (showingLivePreview && !pinnedVisitPattern) || liveSelectedDp;
  const selectedDpBytes = pinnedVisitPattern?.dp ?? (liveSelectedDp && livePattern?.byteLength === detRows * detCols * 4 ? livePattern
    : !showingLivePreview && usesViRoiDp ? viRoiDpBytes : frameBytes);
  const displayedDpBytes = selectedDpBytes?.byteLength === detRows * detCols * 4 ? selectedDpBytes : undefined;

  // DP stats (computed JS-side from frame_bytes, not 4 Python traits) and the
  // histogram input derive from the displayed pattern in the render that shows
  // it, so a new pattern costs one render. When a VI ROI is active, the DP
  // panel shows the ROI-reduced DP, so its stats use the same bytes. Without
  // bytes the last pattern's values stay, as before.
  const dpDerivedRef = React.useRef<{ stats: number[]; histogram: Float32Array | null }>({ stats: [0, 0, 0, 0], histogram: null });
  const dpDerived = React.useMemo(() => {
    if (!displayedDpBytes) return dpDerivedRef.current;
    const rawData = new Float32Array(displayedDpBytes.buffer, displayedDpBytes.byteOffset, displayedDpBytes.byteLength / 4);
    const stats = computeStats(rawData);
    return {
      stats: [stats.mean, stats.min, stats.max, stats.std],
      histogram: dpScaleMode === "log" ? displayLogScale(rawData) : rawData.slice(),
    };
  }, [displayedDpBytes, dpScaleMode]);
  dpDerivedRef.current = dpDerived;
  const dpStats = dpDerived.stats;
  const dpHistogramData = dpDerived.histogram;

  // GPU FFT state
  const gpuFFTRef = React.useRef<DisplayFFT | null>(null);
  const [gpuReady, setGpuReady] = React.useState(false);
  // Frame animation timer (5D time/tilt series)
  const frameBounceDir = React.useRef(1);
  React.useEffect(() => {
    frameBounceDir.current = frameReverse ? -1 : 1;
  }, [frameReverse]);

  React.useEffect(() => {
    if (compareMode) {
      if (framePlaying) setFramePlaying(false);
      return;
    }
    // Playback waits while a scan streams: the view stays on the scan arriving.
    if (!framePlaying || nFrames <= 1 || streaming) return;

    const intervalMs = 1000 / Math.max(0.1, frameFps);
    const timer = setInterval(() => {
      setFrameIdx((prev: number) => {
        let next: number;
        if (frameBoomerang) {
          next = prev + frameBounceDir.current;
          if (next >= nFrames) { frameBounceDir.current = -1; next = nFrames - 2; }
          if (next < 0) { frameBounceDir.current = 1; next = 1; }
          next = Math.max(0, Math.min(nFrames - 1, next));
        } else {
          next = prev + (frameReverse ? -1 : 1);
          if (next >= nFrames) {
            if (frameLoop) return 0;
            setFramePlaying(false);
            return prev;
          }
          if (next < 0) {
            if (frameLoop) return nFrames - 1;
            setFramePlaying(false);
            return prev;
          }
        }
        return next;
      });
    }, intervalMs);

    return () => clearInterval(timer);
  }, [compareMode, framePlaying, nFrames, frameFps, frameLoop, frameReverse, frameBoomerang, setFrameIdx, setFramePlaying, streaming]);

  // Initialize WebGPU FFT & GPU display engine cleanly on mount / GPU loss
  React.useEffect(() => {
    let disposed = false;
    getDisplayFFT().then(fft => {
      if (!disposed && fft) {
        gpuFFTRef.current = fft;
        setGpuReady(true);
      }
    }).catch(() => {});
    const initFftDisplay = (device: GPUDevice | null) => {
      if (disposed || !device) return;
      const cmapEngine = ensureViGpuColormap(device);
      if (!fftGpuEngineRef.current) {
        fftGpuEngineRef.current = new GPUFftDisplayEngine(cmapEngine);
      }
      void fftGpuEngineRef.current.ensureReady().then((ok) => {
        if (!disposed && ok) {
          fftGpuReadyRef.current = true;
          setFftGpuReady(true);
        }
      }).catch(() => {});
    };
    const dev = currentGPUDevice();
    if (dev) {
      initFftDisplay(dev);
    } else {
      void getGPUDevice().then(initFftDisplay).catch(() => {});
    }
    const stopLoss = onGPULost(() => {
      if (disposed) return;
      unconfigureGpuContext(virtualGpuContextRef.current?.context);
      virtualGpuContextRef.current = null;
      virtualGpuCaptureRef.current = null;
      unconfigureGpuContext(fftGpuContextRef.current?.context);
      fftGpuContextRef.current = null;
      fftGpuEngineRef.current?.dispose();
      fftGpuEngineRef.current = null;
      fftGpuReadyRef.current = false;
      setFftGpuReady(false);
    });
    return () => {
      disposed = true;
      stopLoss();
    };
  }, [ensureViGpuColormap, unconfigureGpuContext]);

  // Root element ref (theme-aware styling handled via CSS variables)
  const rootRef = React.useRef<HTMLDivElement>(null);
  useHideStaticFallback(model, rootRef);

  // Zoom state
  const [dpZoom, setDpZoom] = React.useState(1);
  const [dpPanX, setDpPanX] = React.useState(0);
  const [dpPanY, setDpPanY] = React.useState(0);
  const [viZoom, setViZoom] = React.useState(1);
  const [viPanX, setViPanX] = React.useState(0);
  const [viPanY, setViPanY] = React.useState(0);
  const [fftZoom, setFftZoom] = React.useState(1);
  const [fftPanX, setFftPanX] = React.useState(0);
  const [fftPanY, setFftPanY] = React.useState(0);
  // Live view refs for rAF-coalesced wheel zoom. A Mac trackpad fires MANY wheel
  // events per frame; without coalescing each one triggers a full re-render of
  // this large component and zoom feels laggy. The handler accumulates against
  // the ref (synchronous, accurate) and flushes to React state once per frame.
  const dpViewRef = React.useRef({ zoom: 1, panX: 0, panY: 0, raf: 0 });
  const viViewRef = React.useRef({ zoom: 1, panX: 0, panY: 0, raf: 0 });
  const fftViewRef = React.useRef({ zoom: 1, panX: 0, panY: 0, raf: 0 });
  const panelPan = React.useMemo(() => ({ dp: createPanelPan(), vi: createPanelPan() }), []);
  const [dpPanTool, setDpPanTool] = React.useState(false);
  const [viPanTool, setViPanTool] = React.useState(false);
  React.useEffect(() => { if (dpZoom <= 1) setDpPanTool(false); }, [dpZoom]);
  React.useEffect(() => { if (viZoom <= 1 || regionMapSize) setViPanTool(false); }, [viZoom, regionMapSize]);
  React.useEffect(() => { const view = dpViewRef.current; view.zoom = dpZoom; view.panX = dpPanX; view.panY = dpPanY; }, [dpZoom, dpPanX, dpPanY]);
  React.useEffect(() => { const view = viViewRef.current; view.zoom = viZoom; view.panX = viPanX; view.panY = viPanY; }, [viZoom, viPanX, viPanY]);
  React.useEffect(() => { const view = fftViewRef.current; view.zoom = fftZoom; view.panX = fftPanX; view.panY = fftPanY; }, [fftZoom, fftPanX, fftPanY]);
  const [fftScaleMode, setFftScaleMode] = useModelState<"linear" | "log">("fft_scale_mode");
  const [fftColormap, setFftColormap] = useModelState<string>("fft_colormap");
  const [fftAuto, setFftAuto] = useModelState<boolean>("fft_auto");
  const [fftVminPct, setFftVminPct] = useModelState<number>("fft_vmin_pct");
  const [fftVmaxPct, setFftVmaxPct] = useModelState<number>("fft_vmax_pct");
  // Remember the manual histogram thumbs from BEFORE Auto was switched on, so
  // switching Auto back off restores the user's previous range instead of
  // leaving whatever the auto pass (or a mid-auto thumb drag) left behind.
  const fftPreAutoPctRef = React.useRef<[number, number] | null>(null);
  const toggleFftAuto = React.useCallback((on: boolean) => {
    if (on) {
      fftPreAutoPctRef.current = [fftVminPct, fftVmaxPct];
    } else if (fftPreAutoPctRef.current) {
      const [savedVminPct, savedVmaxPct] = fftPreAutoPctRef.current;
      setFftVminPct(savedVminPct); setFftVmaxPct(savedVmaxPct);
      fftPreAutoPctRef.current = null;
    }
    setFftAuto(on);
  }, [fftVminPct, fftVmaxPct, setFftAuto, setFftVminPct, setFftVmaxPct]);
  const [fftStats, setFftStats] = React.useState<number[] | null>(null);  // [mean, min, max, std]
  const [fftHistogramData, setFftHistogramData] = React.useState<Float32Array | null>(null);
  const [fftDataMin, setFftDataMin] = React.useState(0);
  const [fftDataMax, setFftDataMax] = React.useState(1);
  // Cleared by every new virtual image; an unchanged null must not re-render the widget.
  const [fftClickInfo, setFftClickInfo] = useChangedState<{
    row: number; col: number; distPx: number;
    spatialFreq: number | null; dSpacing: number | null;
  } | null>(null);
  const fftClickStartRef = React.useRef<{ x: number; y: number } | null>(null);

  const handleRootMouseDownCapture = React.useCallback((event: React.MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement | null;
    if (target?.closest("canvas")) rootRef.current?.focus({ preventScroll: true });
  }, []);

  const handleKeyDown = React.useCallback((event: React.KeyboardEvent<HTMLDivElement>) => {
    if (shouldIgnoreWidgetShortcut(event.target, event.key)) return;

    const step = event.shiftKey ? 10 : 1;
    let handled = false;

    switch (event.key) {
        case "ArrowUp":
          setPosRow(Math.max(0, posRow - step));
          handled = true;
          break;
        case "ArrowDown":
          setPosRow(Math.min(shapeRows - 1, posRow + step));
          handled = true;
          break;
        case "ArrowLeft":
          setPosCol(Math.max(0, posCol - step));
          handled = true;
          break;
        case "ArrowRight":
          setPosCol(Math.min(shapeCols - 1, posCol + step));
          handled = true;
          break;
        case "r":
        case "R":
          setDpZoom(1); setDpPanX(0); setDpPanY(0);
          setViZoom(1); setViPanX(0); setViPanY(0);
          setFftZoom(1); setFftPanX(0); setFftPanY(0);
          handled = true;
          break;
        case "[":
          if (nFrames > 1 && !streaming) {
            setFrameIdx((shown: number) => Math.max(0, shown - 1));
            handled = true;
          }
          break;
        case "]":
          if (nFrames > 1 && !streaming) {
            setFrameIdx((shown: number) => Math.min(nFrames - 1, shown + 1));
            handled = true;
          }
          break;
        case " ":
          // The multiple view shows every dataset at once and has no playback.
          if (nFrames > 1 && !compareMode && !streaming) {
            setFramePlaying(!framePlaying);
            handled = true;
          }
          break;
        case "Escape":
          rootRef.current?.blur();
          handled = true;
          break;
    }

    if (handled) {
      event.preventDefault();
      event.stopPropagation();
    }
  }, [
    compareMode, framePlaying, nFrames, streaming,
    posCol, posRow, setFrameIdx, setFramePlaying, setPosCol, setPosRow, shapeCols, shapeRows,
  ]);

  // Sync local state
  React.useEffect(() => {
    if (!isDraggingDP && !isDraggingResize && !centerRequests.isPending()) { setLocalKCol(roiCenterCol); setLocalKRow(roiCenterRow); }
  }, [roiCenterCol, roiCenterRow, isDraggingDP, isDraggingResize, centerRequests]);

  React.useEffect(() => {
    scanPositionCurrentRef.current = [Math.round(posRow), Math.round(posCol)];
    if (isDraggingVI) return;
    const optimistic = scanPositionOptimisticRef.current;
    if (optimistic) {
      if (Math.round(posRow) !== optimistic[0] || Math.round(posCol) !== optimistic[1]) return;
      scanPositionOptimisticRef.current = null;
    }
    scanPositionLiveRef.current = null;
    setLocalPosRow(posRow);
    setLocalPosCol(posCol);
  }, [posRow, posCol, isDraggingVI]);

  const updateScanPosition = React.useCallback((row: number, col: number, commit = false) => {
    queueScanPosition(row, col);
    if (commit) flushScanPosition();
  }, [flushScanPosition, queueScanPosition]);

  // Sync VI ROI local state
  React.useEffect(() => {
    if (!isDraggingViRoi && !isDraggingViRoiResize && !regionRequests.isPending()) {
      setLocalViRoiCenterRow(Number.isFinite(viRoiCenterRow) ? viRoiCenterRow : shapeRows / 2);
      setLocalViRoiCenterCol(Number.isFinite(viRoiCenterCol) ? viRoiCenterCol : shapeCols / 2);
    }
  }, [viRoiCenterRow, viRoiCenterCol, isDraggingViRoi, isDraggingViRoiResize, shapeRows, shapeCols]);

  // Canvas refs
  const dpCanvasRef = React.useRef<HTMLCanvasElement>(null);
  const dpOverlayRef = React.useRef<HTMLCanvasElement>(null);
  const dpUiRef = React.useRef<HTMLCanvasElement>(null);  // High-DPI UI overlay for scale bar
  const dpOffscreenRef = React.useRef<HTMLCanvasElement | null>(null);
  const dpImageDataRef = React.useRef<ImageData | null>(null);
  const dpNeedsStagingRef = React.useRef(true);
  const dpLogBufferRef = React.useRef<Float32Array | null>(null);
  const virtualGpuCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const attachVirtualGpuCanvas = React.useCallback((canvas: HTMLCanvasElement | null) => {
    if (virtualGpuCanvasRef.current !== canvas) {
      unconfigureGpuContext(virtualGpuContextRef.current?.context);
      virtualGpuContextRef.current = null;
      virtualGpuCaptureRef.current = null;
      virtualGpuCanvasRef.current = canvas;
    }
  }, [unconfigureGpuContext]);
  const virtualCanvasRef = React.useRef<HTMLCanvasElement>(null);
  const virtualOverlayRef = React.useRef<HTMLCanvasElement>(null);
  const viUiRef = React.useRef<HTMLCanvasElement>(null);  // High-DPI UI overlay for scale bar
  const viOffscreenRef = React.useRef<HTMLCanvasElement | null>(null);
  const viOffscreenPhaseOriginRef = React.useRef("");
  const viPhaseOriginLabelRef = React.useRef<HTMLSpanElement | null>(null);
  const paintLiveRegion = React.useRef<((image: RegionImage) => void) | null>(null);
  const viImageDataRef = React.useRef<ImageData | null>(null);
  const fftCanvasRef = React.useRef<HTMLCanvasElement>(null);
  const fftGpuCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const fftGpuActiveRef = React.useRef(false);
  const [fftGpuActive, setFftGpuActiveState] = React.useState(false);
  const setFftGpuActive = React.useCallback((active: boolean) => {
    fftGpuActiveRef.current = active;
    setFftGpuActiveState(prev => (prev === active ? prev : active));
  }, []);
  const attachFftGpuCanvas = React.useCallback((canvas: HTMLCanvasElement | null) => {
    if (fftGpuCanvasRef.current !== canvas) {
      unconfigureGpuContext(fftGpuContextRef.current?.context);
      fftGpuContextRef.current = null;
      fftGpuCanvasRef.current = canvas;
    }
  }, [unconfigureGpuContext]);
  const [fftHistogramBins, setFftHistogramBins] = React.useState<Uint32Array | number[] | null>(null);
  const fftRangeTokenRef = React.useRef(0);
  const fftRetainTimerRef = React.useRef(0);
  const fftGpuInputKeyRef = React.useRef("");
  const fftGpuScaleKeyRef = React.useRef("");
  const fftOverlayRef = React.useRef<HTMLCanvasElement>(null);
  const fftOffscreenRef = React.useRef<HTMLCanvasElement | null>(null);
  const fftImageDataRef = React.useRef<ImageData | null>(null);

  type TouchPanelKind = "dp" | "vi" | "fft";
  type TouchTransformState = {
    kind: TouchPanelKind;
    mode: "pan" | "pinch";
    startX: number;
    startY: number;
    startDistance: number;
    startMidX: number;
    startMidY: number;
    startZoom: number;
    startPanX: number;
    startPanY: number;
  };
  const touchTransformRef = React.useRef<TouchTransformState | null>(null);
  const lastTapRef = React.useRef<{ kind: TouchPanelKind; time: number } | null>(null);

  // Offscreen version counters: bumped when colormap/data change, the cheap draw effects depend on them
  const [viOffscreenVersion, setViOffscreenVersion] = React.useState(0);
  const [fftOffscreenVersion, setFftOffscreenVersion] = React.useState(0);

  // Cached colorbar vmin/vmax: computed in the expensive DP effect, reused by the UI overlay without recomputing
  const dpColorbarVminRef = React.useRef(0);
  const dpColorbarVmaxRef = React.useRef(1);

  // Device pixel ratio for high-DPI UI overlays and docked FFT backing resolution
  const DPR = useDevicePixelRatio();
  const fftLogicalWidth = fftCropDims?.fftWidth ?? nextPow2(Math.max(2, shapeCols));
  const fftLogicalHeight = fftCropDims?.fftHeight ?? nextPow2(Math.max(2, shapeRows));
  const fftRenderWidth = Math.max(fftLogicalWidth, Math.round(viCanvasWidth * DPR));
  const fftRenderHeight = Math.max(fftLogicalHeight, Math.round(viCanvasHeight * DPR));
  React.useEffect(() => () => {
    if (fftRetainTimerRef.current) window.clearTimeout(fftRetainTimerRef.current);
  }, []);

  // ─────────────────────────────────────────────────────────────────────────
  // Effects: Canvas Rendering & Animation
  // ─────────────────────────────────────────────────────────────────────────

  // The wheel over a canvas zooms it and must not scroll the page. React attaches onWheel as a passive
  // listener, where preventDefault does nothing, so each overlay gets a native non-passive one. The overlays
  // mount after the first patterns arrive and remount
  // with the FFT and the scan grid, so every render checks which canvases are mounted.
  const wheelLockedRef = React.useRef(new Set<HTMLCanvasElement>());
  React.useEffect(() => {
    const locked = wheelLockedRef.current;
    const mounted = [dpOverlayRef.current, virtualOverlayRef.current, fftOverlayRef.current]
      .filter((canvas): canvas is HTMLCanvasElement => canvas !== null);
    locked.forEach(canvas => {
      if (mounted.includes(canvas)) return;
      canvas.removeEventListener("wheel", keepWheelFromPage);
      locked.delete(canvas);
    });
    mounted.forEach(canvas => {
      if (locked.has(canvas)) return;
      canvas.addEventListener("wheel", keepWheelFromPage, { passive: false });
      locked.add(canvas);
    });
  });
  React.useEffect(() => () => {
    wheelLockedRef.current.forEach(canvas => canvas.removeEventListener("wheel", keepWheelFromPage));
    wheelLockedRef.current.clear();
  }, []);

  // Store raw data for filtering/FFT
  const rawVirtualImageRef = React.useRef<Float32Array | null>(null);
  const viDisplayRangeRef = React.useRef<{
    version: number; log: boolean; percentiles: Percentiles | null;
    min: number; max: number; vmin: number; vmax: number;
  } | null>(null);
  const fftMagnitudeRef = React.useRef<Float32Array | null>(null);
  const fftMagCacheRef = React.useRef<Float32Array | null>(null);

  // Parse displayed image bytes into Float32Array and apply scale for histogram.
  // For DPC/direct ptychography product maps this is a view into vi_product_maps_bytes, so source
  // switching reuses the static map payload instead of asking Python to resend it.
  React.useEffect(() => {
    const numFloats = shapeRows * shapeCols;
    // Dimensions and pixels can arrive in separate comm messages when Live
    // restarts at a different size. Do not interpret the previous grid's bytes
    // as the new one; the canvas keeps its last paint until matching data arrives.
    if (displayedVirtualImageBytes?.byteLength !== numFloats * 4) {
      rawVirtualImageRef.current = null;
      if (!compareMode) setViStats([]);
      return;
    }
    const rawData = new Float32Array(displayedVirtualImageBytes.buffer, displayedVirtualImageBytes.byteOffset, numFloats);

    // Comm payloads are immutable. Retain their view for hover/profile and
    // copy only in operations that mutate their input (such as the FFT).
    rawVirtualImageRef.current = rawData;
    rawVirtualImageVersionRef.current += 1;

    // Compute stats + min/max JS-side (replaces removed Python vi_stats / vi_data_min / vi_data_max traits).
    // Python sending bytes + 4 separate stat traits caused a comm-message ordering race on rapid
    // preset clicks: bytes from click N could arrive with min/max from click N-1, normalizing
    // the colormap to the wrong range and producing a uniform-color VI flash.
    if (!compareMode) {
      const stats = computeStats(rawData);
      setViStats([stats.mean, stats.min, stats.max, stats.std]);
      viDisplayRangeRef.current = { min: stats.min, max: stats.max,
        vmin: stats.min, vmax: stats.max, version: rawVirtualImageVersionRef.current, log: false, percentiles: null };
      if (isDpcGpuSource(activeViSource)) {
        const span = Math.max(Math.abs(stats.min), Math.abs(stats.max), 1e-12);
        setViDataMin(-span);
        setViDataMax(span);
      } else {
        setViDataMin(stats.min);
        setViDataMax(stats.max);
      }
    }

  }, [activeViSource, compareMode, displayedVirtualImageBytes, setViStats, shapeCols, shapeRows]);

  // A kernel-backed notebook sends only its reduced image. Keep that scalar
  // image on the browser GPU too: presentation must not recolor 4K pixels on
  // the main thread whenever contrast, pan, zoom, or smoothing changes. Once the
  // device exists the upload runs here, before the histogram and present effects
  // below, so the image that arrived is presented in the render that brought it.
  React.useEffect(() => {
    if (offline || compareMode || activeViSource !== "roi" || !displayedVirtualImageBytes) return;
    if (displayedVirtualImageBytes.byteLength !== shapeRows * shapeCols * 4) return;
    let cancelled = false;
    const upload = (device: GPUDevice) => {
      const engine = ensureViGpuColormap(device);
      const raw = new Float32Array(displayedVirtualImageBytes.buffer,
        displayedVirtualImageBytes.byteOffset, shapeRows * shapeCols);
      viSlotSourceBufferRef.current = null;
      engine.uploadData(VI_GPU_SLOT, raw, shapeCols, shapeRows, undefined, true);
      viGpuImageRef.current = {
        source: "roi", slot: VI_GPU_SLOT, width: shapeCols, height: shapeRows,
        rangeMode: "cpu", rawVersionAfter: rawVirtualImageVersionRef.current,
      };
    };
    const device = currentGPUDevice();
    if (device) {
      try { upload(device); } catch (error) { clearViGpuDisplay(); console.warn("Virtual image GPU upload failed", error); }
      return;
    }
    void getGPUDevice().then(device => {
      if (!device || cancelled) return;
      upload(device);
      setViGpuVersion(version => version + 1);
    }).catch(error => {
      if (!cancelled) { clearViGpuDisplay(); console.warn("Virtual image GPU upload failed", error); }
    });
    return () => { cancelled = true; };
  }, [activeViSource, compareMode, displayedVirtualImageBytes, offline,
    shapeRows, shapeCols, ensureViGpuColormap, clearViGpuDisplay]);

  React.useEffect(() => {
    const raw = rawVirtualImageRef.current;
    if (dpRoiInteractiveRef.current || compareMode || !raw) return;
    let cancelled = false;
    // A small histogram is all the UI needs. Avoid another full image copy
    // and a main-thread binning pass when the scalar image is on WebGPU.
    const engine = viGpuColormapRef.current;
    const gpuImage = viGpuImageRef.current;
    if (engine && activeViSource === "roi" && gpuImage?.source === activeViSource) {
      setViHistogramData(null);
      void readSettledCompareHistogram(engine, [gpuImage.slot], viScaleMode === "log", () => !cancelled && !dpRoiInteractiveRef.current)
        .then(summary => {
          if (!summary || cancelled) return;
          setViHistogramBins(summary.bins);
          setViDataMin(summary.min);
          setViDataMax(summary.max);
        }).catch(error => {
          if (!cancelled) console.warn("Virtual image histogram failed", error);
        });
    } else {
      setViHistogramBins(null);
      setViHistogramData(viScaleMode === "log" ? displayLogScale(raw) : raw);
    }
    return () => { cancelled = true; };
  }, [activeViSource, compareMode, displayedVirtualImageBytes, viGpuVersion, viScaleMode]);

  React.useEffect(() => {
    if (!compareMode) return;
    const expectedFloats = Math.max(0, (comparePanelCount || 0) * shapeRows * shapeCols);
    if (!displayedCompareVirtualImageBytes || expectedFloats === 0 || displayedCompareVirtualImageBytes.byteLength < expectedFloats * 4) {
      setViStats([]);
      return;
    }
    const rawData = new Float32Array(
      displayedCompareVirtualImageBytes.buffer,
      displayedCompareVirtualImageBytes.byteOffset,
      expectedFloats,
    );
    let cancelled = false;
    const updateHostStats = () => {
      const stats = computeStats(rawData);
      setViStats([stats.mean, stats.min, stats.max, stats.std]);
      if (isDpcGpuSource(activeViSource)) {
        const span = Math.max(Math.abs(stats.min), Math.abs(stats.max), 1e-12);
        setViDataMin(-span);
        setViDataMax(span);
      } else {
        setViDataMin(stats.min);
        setViDataMax(stats.max);
      }
    };
    // Python sends a stack of full-resolution scalar images. Retain each
    // panel on WebGPU, just as for a single notebook image. A detector drag
    // must not recolor and histogram every panel on the main thread.
    if (!offline && activeViSource === "roi") {
      void getGPUDevice().then(device => {
        if (cancelled) return;
        if (!device) {
          updateHostStats();
          setViHistogramBins(null);
          setViHistogramData(viScaleMode === "log" ? displayLogScale(rawData) : rawData);
          return;
        }
        const engine = ensureViGpuColormap(device);
        const frames = (comparePanelIndices || []).slice(0, comparePanelCount);
        const changes = streamPanelChanges(displayedCompareVirtualImageBytes);
        const incremental = changes?.base.deref() === compareGpuSnapshotRef.current
          && frames.every((frame, index) => compareGpuSlotsRef.current.get(frame) === COMPARE_GPU_SLOT_BASE + index);
        frames.forEach((frame, index) => {
          const slot = COMPARE_GPU_SLOT_BASE + index;
          const start = index * shapeRows * shapeCols;
          if (!incremental || changes!.slots.has(index)) {
            engine.uploadData(slot, rawData.subarray(start, start + shapeRows * shapeCols),
              shapeCols, shapeRows, undefined, true);
          }
          compareGpuSlotsRef.current.set(frame, slot);
        });
        compareGpuSnapshotRef.current = displayedCompareVirtualImageBytes;
        const visible = new Set(frames);
        for (const frame of compareGpuSlotsRef.current.keys()) {
          if (!visible.has(frame)) {
            compareGpuSlotsRef.current.delete(frame);
            compareGpuRangesRef.current.delete(frame);
          }
        }
        if (!dpRoiInteractiveRef.current) {
          compareHistogramPendingSettleRef.current = false;
          updateHostStats();
        }
        setViHistogramData(null);
        // Present the uploaded slots without waiting for another React commit.
        // The version still handles initialization and changes to the layout.
        compareGpuRenderNowRef.current?.();
        setCompareGpuVersion(version => version + 1);
      }).catch(error => {
        if (!cancelled) console.warn("Comparison image GPU upload failed", error);
      });
    } else if (!dpRoiInteractiveRef.current) {
      if (!offline && compareGpuSlotsRef.current.size) {
        compareGpuSlotsRef.current.clear();
        compareGpuRangesRef.current.clear();
        setCompareGpuVersion(version => version + 1);
      }
      updateHostStats();
      setViHistogramBins(null);
      setViHistogramData(viScaleMode === "log" ? displayLogScale(rawData) : rawData);
    }
    return () => { cancelled = true; };
  }, [activeViSource, compareMode, comparePanelCount, comparePanelIndices,
    displayedCompareVirtualImageBytes, offline, setViStats, shapeCols, shapeRows,
    viScaleMode, ensureViGpuColormap]);

  React.useEffect(() => {
    if (offline) return;
    const finalize = () => {
      compareHistogramPendingSettleRef.current = false;
      setCompareGpuVersion(version => version + 1);
      if (!compareMode && activeViSource === "roi") {
        setViGpuVersion(version => version + 1);
      }
    };
    requestViFinalizeRef.current = finalize;
    return () => {
      if (requestViFinalizeRef.current === finalize) requestViFinalizeRef.current = null;
    };
  }, [activeViSource, compareMode, offline]);

  React.useEffect(() => {
    if (!compareMode || activeViSource !== "roi") return;
    if (dpRoiInteractiveRef.current || compareHistogramPendingSettleRef.current) return;
    const engine = viGpuColormapRef.current;
    if (!engine) return;
    const entries = visibleCompareHistogramFrames.flatMap(frame => {
      const slot = compareGpuSlotsRef.current.get(frame);
      return slot === undefined ? [] : [{ frame, slot }];
    });
    const slotIndices = entries.map(({ slot }) => slot);
    if (slotIndices.length === 0) return;

    let cancelled = false;
    const generation = ++compareGpuHistogramGenRef.current;
    const isCurrent = () => !cancelled
      && generation === compareGpuHistogramGenRef.current
      && !dpRoiInteractiveRef.current && !compareHistogramPendingSettleRef.current;
    const timer = window.setTimeout(() => {
      void (async () => {
        // The final image can arrive before pointer release. Refresh each
        // tile's range even when release produces no further Python payload.
        if (!offline) {
          const ranges = await engine.computeRangeBatch(slotIndices);
          if (!isCurrent()) return null;
          entries.forEach(({ frame }, index) => compareGpuRangesRef.current.set(frame, ranges[index]));
          compareGpuRenderNowRef.current?.();
        }
        return readSettledCompareHistogram(engine, slotIndices, viScaleMode === "log", isCurrent);
      })()
        .then(summary => {
          if (!summary || !isCurrent()) return;
          setViDataMin(summary.min);
          setViDataMax(summary.max);
          setViHistogramData(null);
          setViHistogramBins(summary.bins);
        })
        .catch(error => {
          if (isCurrent()) console.warn("Show4DSTEM multiple histogram update failed", error);
        });
    }, 120);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [activeViSource, compareGpuVersion, compareMode, offline, viScaleMode, visibleCompareHistogramFrames]);

  // Cheap: zoom/pan redraw is one drawImage from the cached offscreen canvas.
  const paintDpCanvas = () => {
    const pixels = dpImageDataRef.current;
    if (!pixels || !dpCanvasRef.current) return;
    const canvas = dpCanvasRef.current;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    const identity = dpZoom === 1 && dpPanX === 0 && dpPanY === 0;
    if (identity && pixels.width === canvas.width && pixels.height === canvas.height) {
      // Exact pixel copy at identity view avoids unnecessary resampling.
      ctx.putImageData(pixels, 0, 0);
    } else {
      const offscreen = dpOffscreenRef.current ?? (dpOffscreenRef.current = document.createElement("canvas"));
      if (dpNeedsStagingRef.current) {
        if (offscreen.width !== pixels.width) offscreen.width = pixels.width;
        if (offscreen.height !== pixels.height) offscreen.height = pixels.height;
        // The Chrome/NVIDIA canvas needs CPU backing for reliable pixel writes.
        const staging = offscreen.getContext("2d", { willReadFrequently: true });
        if (!staging) return;
        staging.putImageData(pixels, 0, 0);
        dpNeedsStagingRef.current = false;
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.save();
      ctx.translate(dpPanX, dpPanY);
      ctx.scale(dpZoom, dpZoom);
      ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);   // fills it, also for a frame at another detector size
      ctx.restore();
    }
  };
  // The DP UI overlay draws the colorbar from the limits cached below; it is declared further down.
  const drawDpUiRef = React.useRef<(() => void) | null>(null);
  const paintedDp = React.useRef<DataView | null>(null);
  const dpHeader = React.useRef<HTMLDivElement>(null);
  const dpHeaderTitle = () => {
    const label = visitProbeKey
      ? (pinnedVisitPattern?.dp === paintedDp.current
        ? `DP at (${pinnedVisitPattern.row}, ${pinnedVisitPattern.col})${pinnedVisitPattern.scan !== preview?.scan ? " · previous frame" : ""}`
        : "Live diffraction")
      : diffractionPositionLabel(model.get("live_phase_preview"), paintedDp.current, localPosRow, localPosCol);
    return `${label} · k (${Math.round(localKRow)}, ${Math.round(localKCol)})`;
  };
  const paintPointDpTitle = () => {
    if ((visitProbeKey || model.get("live_phase_preview")?.point) && dpHeader.current) {
      const title = dpHeaderTitle();
      if (dpHeader.current.title !== title) dpHeader.current.title = title;
    }
  };
  const dpPaintSettings = React.useMemo(() => Symbol(),
    [detRows, detCols, dpColormap, dpVminPct, dpVmaxPct, dpScaleMode, traitDpVmin, traitDpVmax, dpPercentiles]);
  const dpLastPaint = React.useRef<{ settings: symbol | null; canvas: HTMLCanvasElement | null }>({ settings: null, canvas: null });

  // Render DP with zoom (use summed DP when VI ROI is active)
  // Expensive: colormap + data processing → cached offscreen canvas, painted
  // into the visible canvas before the browser paints the render that brought
  // the pattern (a layout effect, so a new pattern costs no second render). While a scan arrives its newest
  // pattern is drawn by the same code from an animation frame (`fromFrame`), without a render: the histogram
  // handles and the overlay then wait for the component's next render.
  const renderDpPattern = (sourceBytes: DataView | null | undefined, fromFrame: boolean) => {
    if (sourceBytes?.byteLength !== detRows * detCols * 4) return;

    const lut = COLORMAPS[dpColormap] || COLORMAPS.inferno;

    const rawData = new Float32Array(sourceBytes.buffer, sourceBytes.byteOffset, sourceBytes.byteLength / 4);
    const log = dpScaleMode === "log";
    const values = log ? displayLogScale(rawData, dpLogBufferRef.current) : rawData;
    if (log) dpLogBufferRef.current = values;

    let vmin: number, vmax: number;
    if (traitDpVmin != null && traitDpVmax != null) {
      vmin = log ? displayLog(traitDpVmin) : traitDpVmin;
      vmax = log ? displayLog(traitDpVmax) : traitDpVmax;
    } else if (dpPercentiles) {
      const { vmin: low, vmax: high, min, max } = percentileClip(values, dpPercentiles[0], dpPercentiles[1]);
      vmin = low;
      vmax = high;
      // The handles follow the percentiles, so the histogram shows what is drawn.
      const handles = fromFrame ? null : handlePositions(vmin, vmax, min, max);
      if (handles && Math.abs(handles[0] - dpVminPct) > 0.5) setDpVminPct(handles[0]);
      if (handles && Math.abs(handles[1] - dpVmaxPct) > 0.5) setDpVmaxPct(handles[1]);
    } else {
      const { min, max } = findDataRange(values);
      ({ vmin, vmax } = sliderRange(min, max, dpVminPct, dpVmaxPct));
    }

    let imgData = dpImageDataRef.current;
    if (imgData?.width !== detCols || imgData?.height !== detRows) {
      imgData = new ImageData(detCols, detRows);
      dpImageDataRef.current = imgData;
    }
    applyColormap(values, imgData.data, lut, vmin, vmax);
    dpNeedsStagingRef.current = true;
    // Cache colorbar range for the UI overlay (avoids recomputing findDataRange on every zoom/pan)
    dpColorbarVminRef.current = vmin;
    dpColorbarVmaxRef.current = vmax;
    paintDpCanvas();
    // A new DP render also updates cached colorbar limits, without an ROI edit.
    if (!fromFrame || showDpColorbar) drawDpUiRef.current?.();
    paintedDp.current = sourceBytes;
    dpLastPaint.current.settings = dpPaintSettings;
    dpLastPaint.current.canvas = dpCanvasRef.current;
    paintPointDpTitle();
  };
  // While a scan arrives the newest pattern may be newer than the one in state: never draw an older one over it.
  React.useLayoutEffect(() => {
    const newest = livePatternRef.current;
    const matching = liveDp && newest?.byteLength === detRows * detCols * 4 ? newest : displayedDpBytes;
    // Binning can resize the canvas before its new pattern arrives. Present
    // the last coloured image until the payload matches the new dimensions.
    if (!matching) paintDpCanvas();
    else if (liveDp && matching === paintedDp.current && dpLastPaint.current.settings === dpPaintSettings
             && dpLastPaint.current.canvas === dpCanvasRef.current && dpPercentiles == null) {
      // Live stats and histograms update on a slower React tick. The matching
      // pattern was already painted by the animation frame with these settings.
      paintPointDpTitle();
    } else renderDpPattern(matching, false);
  },
    [displayedDpBytes, dpPaintSettings, setDpVminPct, setDpVmaxPct, liveDp]);
  drawLivePatternRef.current = liveDp ? () => renderDpPattern(livePatternRef.current, true) : null;

  // useLayoutEffect prevents black flash when canvas dimensions change (resize)
  React.useLayoutEffect(() => paintDpCanvas(), [dpZoom, dpPanX, dpPanY]);

  // Expensive: VI colormap + data processing → cached offscreen canvas. While a scan arrives the image is drawn
  // from an animation frame (`fromFrame`), without a render in between, and only the rows that changed are
  // coloured again: the contrast range is read a few times a second from a sample of the image, and the whole
  // image is coloured again only when that range has moved.
  const viLivePaintRef = React.useRef<{ key: string; array: Float32Array; vmin: number; vmax: number; at: number } | null>(null);
  const viLiveSampleRef = React.useRef<Float32Array | null>(null);
  const viLiveLogBufferRef = React.useRef<Float32Array | null>(null);
  const drawViOffscreen = (fromFrame: boolean) => {
    // The GPU canvas is hidden while a live row preview is shown (viGpuVisible), so the preview is drawn here:
    // skipping it left BF, ABF and ADF black for the whole of every streamed scan.
    if (
      !liveImage
      && !compareMode
      && !viDetail
      && viGpuImageRef.current
      && activeViSource === viGpuImageRef.current.source
    ) {
      return;
    }

    const width = viDetail ? viDetail.cols : shapeCols;
    const height = viDetail ? viDetail.rows : shapeRows;
    const factor = viDetail ? viDetail.factor : 1;
    // The array rows are written into while a scan arrives, else the image in state.
    const filtered = viDetail ? viDetail.data : streaming && liveDrawn && !hoverPresetImage ? liveDrawn : rawVirtualImageRef.current;
    if (filtered?.length !== width * height) return;
    const log = viScaleMode === "log";

    // After the detector area moved during a scan, the positions not yet summed over the new area are on
    // another scale: the contrast is that of the positions already summed, and the rows below them keep the
    // colours they had (the image before stays until the new one has data).
    const summed = liveImagePositionsShown && liveImagePositions.moved() && !viDetail
      ? liveImagePositions.received() : 0;
    const partlySummed = summed > 0 && summed < filtered.length;
    const colouredRows = partlySummed ? Math.ceil(summed / width) : height;

    const paintKey = [width, height, viDisplayLutKey, viScaleMode, traitViVmin, traitViVmax, viPercentiles?.join("-"),
      viVminPct, viVmaxPct, activeViSource, liveShown, liveImagePositionsShown ? liveImagePositions.scan() : "",
      liveImagePositionsShown ? liveImagePositions.generation() : ""].join("|");
    const before = viLivePaintRef.current?.key === paintKey && viLivePaintRef.current.array === filtered
      ? viLivePaintRef.current : null;
    const now = performance.now();
    let vmin: number, vmax: number;
    let rangeMoved = true;
    let scaledWhole: Float32Array | null = null;
    if (streaming && fromFrame && before && now - before.at < LIVE_RANGE_MS) {
      ({ vmin, vmax } = before);
      rangeMoved = false;
    } else {
      // Compute min/max from the data itself. Do NOT use Python's viDataMin/viDataMax traits here: they
      // arrive as separate comm messages and can be stale on rapid preset clicks (BF↔ABF), causing the
      // render to apply the WRONG normalization range and produce a uniform white/black VI panel until comm
      // catches up. While a scan arrives the range is read from a sample: every pixel of a 2048 x 2048 scan
      // at 2 x is 16 million values.
      const length = partlySummed ? summed : filtered.length;
      let ranged: Float32Array;
      scaledWhole = null;
      if (streaming) {
        ranged = sampledValues(filtered, length, LIVE_RANGE_SAMPLES, viLiveSampleRef.current);
        if (ranged.length === LIVE_RANGE_SAMPLES && ranged.buffer !== filtered.buffer) viLiveSampleRef.current = ranged;
        if (log) ranged = displayLogScale(ranged);
      } else {
        ranged = scaledWhole = log ? displayLogScale(filtered) : filtered;
      }
      const range = findDataRange(ranged);
      let dataMin = range.min;
      let dataMax = range.max;
      if (isDpcGpuSource(activeViSource)) {
        const span = Math.max(Math.abs(range.min), Math.abs(range.max), 1e-12);
        dataMin = -span;
        dataMax = span;
      }
      // Apply absolute bounds or percentile clipping
      if (traitViVmin != null && traitViVmax != null) {
        if (log) {
          vmin = displayLog(traitViVmin);
          vmax = displayLog(traitViVmax);
        } else {
          vmin = traitViVmin;
          vmax = traitViVmax;
        }
      } else if (viPercentiles) {
        ({ vmin, vmax } = percentileClip(ranged, viPercentiles[0], viPercentiles[1]));
        const span = dataMax - dataMin;
        // The handles follow the percentiles of the visible canvas.
        if (span > 0 && !fromFrame) {
          const lo = Math.max(0, Math.min(100, ((vmin - dataMin) / span) * 100));
          const hi = Math.max(0, Math.min(100, ((vmax - dataMin) / span) * 100));
          if (Math.abs(lo - viVminPct) > 0.5) setViVminPct(lo);
          if (Math.abs(hi - viVmaxPct) > 0.5) setViVmaxPct(hi);
        }
      } else {
        ({ vmin, vmax } = sliderRange(dataMin, dataMax, viVminPct, viVmaxPct));
      }
      if (streaming && fromFrame && before) {
        // The same range within a fiftieth of its span is the same picture: keep the colours already there.
        const tolerance = Math.abs(before.vmax - before.vmin) / 50;
        if (Math.abs(vmin - before.vmin) <= tolerance && Math.abs(vmax - before.vmax) <= tolerance) {
          ({ vmin, vmax } = before);
          rangeMoved = false;
        }
      }
      viLivePaintRef.current = streaming ? { key: paintKey, array: filtered, vmin, vmax, at: now } : null;
    }

    let offscreen = viOffscreenRef.current;
    if (!offscreen) {
      offscreen = document.createElement("canvas");
      viOffscreenRef.current = offscreen;
    }
    const sizeChanged = offscreen.width !== width || offscreen.height !== height;
    if (sizeChanged) {
      offscreen.width = width;
      offscreen.height = height;
      viImageDataRef.current = null;
    }
    const offCtx = offscreen.getContext("2d");
    if (!offCtx) return;

    let imageData = viImageDataRef.current;
    const fresh = !imageData;
    if (!imageData) {
      imageData = offCtx.createImageData(width, height);
      viImageDataRef.current = imageData;
    }
    // The rows to colour: all of them, or while a scan arrives the ones written since the last draw.
    let first = 0, last = fresh ? height : colouredRows;
    if (streaming) {
      const changed = liveImagePositionsShown ? liveImagePositions.takeDirty(width) : liveRows.takeDirty(liveShown ?? "");
      if (fromFrame && !rangeMoved && !fresh) {
        if (!changed) return;
        first = Math.max(0, changed[0] * factor);
        last = Math.min(height, changed[1] * factor);
      }
    }
    if (last > first) {
      const values = filtered.subarray(first * width, last * width);
      const whole = scaledWhole && first === 0 && last === height ? scaledWhole : null;
      let scaled = whole ?? values;
      if (log && !whole) {
        const reuse = streaming && fromFrame && !rangeMoved;
        if (reuse && (viLiveLogBufferRef.current?.length ?? 0) < values.length) {
          viLiveLogBufferRef.current = new Float32Array(values.length);
        }
        scaled = displayLogScale(values, reuse ? viLiveLogBufferRef.current : null);
      }
      applyColormap(scaled, imageData.data.subarray(first * width * 4, last * width * 4),
        viDisplayLut, vmin, vmax);
      offCtx.putImageData(imageData, 0, 0, 0, first, width, last - first);
      viOffscreenPhaseOriginRef.current = activeViSource === "Direct" && liveRowImage?.completedGeneration
        ? ` · frame ${liveRowImage.scan.replace(/^live_/, "")}` : "";
      if (paintLiveRegion.current && liveShown && !hoverPresetImage && !viDetail) {
        const metadata = model.get("live_phase_preview");
        const positionsShown = liveImagePositionsShown && filtered === liveImagePositions.data();
        const drawnRows = positionsShown ? null : liveRows.get(liveShown, height, width);
        const scan = positionsShown ? liveImagePositions.scan() : drawnRows?.scan;
        if (metadata?.region && isLiveFrame(scan ?? undefined) && metadata.scan === scan && preview?.scan === scan
            && (positionsShown || drawnRows?.data === filtered)) {
          const positions = positionsShown ? liveImagePositions.received() : drawnRows!.measured * width;
          paintLiveRegion.current({canvas: offscreen, region: metadata.region, fieldShape: metadata.field_shape, positions});
        }
      }
    }
    if (fromFrame) paintViCanvas([first, last]); else setViOffscreenVersion(version => version + 1);
  };
  // `liveDrawn` and not the image in state: while a scan arrives the state's view changes with every tick, and
  // the rows are drawn from their animation frame.
  React.useEffect(() => drawViOffscreen(false),
    [activeViSource, streaming && !hoverPresetImage ? liveDrawn : displayedVirtualImageBytes, liveShown, compareMode, shapeRows, shapeCols, viDetail, viGpuVersion, viDisplayLut, viDisplayLutKey, viVminPct, viVmaxPct, viScaleMode, traitViVmin, traitViVmax, viPercentiles]);

  // Present retained reductions directly, including while the pointer is held.
  // Offscreen bitmap snapshots can be black and can lag the latest detector. The
  // virtual_image_bytes trait is still populated afterward so stats, FFT,
  // profile, COPY fallback, and non-WebGPU paths keep working.
  React.useEffect(() => {
    if (streaming) {
      // The incremental canvas owns Live. Keep the retained canvas hidden
      // until its first presentation after Live has ended.
      setViGpuRetainedReady(false);
      return;
    }
    const gpuImage = viGpuImageRef.current;
    const engine = viGpuColormapRef.current;
    const raw = rawVirtualImageRef.current;
    const currentSource = model.get("vi_source");
    if (
      !gpuImage
      || !engine
      || compareMode
      || viDetail
      || (activeViSource !== gpuImage.source && currentSource !== gpuImage.source)
    ) {
      return;
    }

    const expectedPixels = gpuImage.width * gpuImage.height;
    let vmin: number | null = null;
    let vmax: number | null = null;
    const rawReady = Boolean(
      raw
      && raw.length === expectedPixels
      && rawVirtualImageVersionRef.current >= gpuImage.rawVersionAfter,
    );
    if (rawReady && raw) {
      let range = viDisplayRangeRef.current;
      if (!range || range.version !== rawVirtualImageVersionRef.current || range.log !== (viScaleMode === "log") || range.percentiles !== viPercentiles) {
        const scaled = viScaleMode === "log" ? displayLogScale(raw) : raw;
        const bounds = viPercentiles ? percentileClip(scaled, viPercentiles[0], viPercentiles[1]) : findDataRange(scaled);
        range = { vmin: bounds.min, vmax: bounds.max, ...bounds,
          version: rawVirtualImageVersionRef.current, log: viScaleMode === "log", percentiles: viPercentiles };
        viDisplayRangeRef.current = range;
      }
      let dataMin = range.min;
      let dataMax = range.max;
      if (isDpcGpuSource(gpuImage.source)) {
        const span = Math.max(Math.abs(range.min), Math.abs(range.max), 1e-12);
        dataMin = -span;
        dataMax = span;
      }

      if (traitViVmin != null && traitViVmax != null) {
        if (viScaleMode === "log") {
          vmin = displayLog(traitViVmin);
          vmax = displayLog(traitViVmax);
        } else {
          vmin = traitViVmin;
          vmax = traitViVmax;
        }
      } else if (viPercentiles) {
        ({ vmin, vmax } = range);
        const span = dataMax - dataMin;
        if (span > 0) {
          const lo = Math.max(0, Math.min(100, ((vmin - dataMin) / span) * 100));
          const hi = Math.max(0, Math.min(100, ((vmax - dataMin) / span) * 100));
          if (Math.abs(lo - viVminPct) > 0.5) setViVminPct(lo);
          if (Math.abs(hi - viVmaxPct) > 0.5) setViVmaxPct(hi);
        }
      } else {
        ({ vmin, vmax } = sliderRange(dataMin, dataMax, viVminPct, viVmaxPct));
      }
    } else if (traitViVmin != null && traitViVmax != null && viScaleMode !== "log") {
      vmin = traitViVmin;
      vmax = traitViVmax;
    }

    engine.uploadLUT(viDisplayLutKey, viDisplayLut);
    const canvas = virtualGpuCanvasRef.current;
    if (!canvas) return;
    let target = virtualGpuContextRef.current;
    if (!target || target.engine !== engine || canvas.width !== shapeCols || canvas.height !== shapeRows) {
      unconfigureGpuContext(target?.context);
      const context = engine.configureCanvas(canvas, shapeCols, shapeRows);
      if (!context) { setViGpuRetainedReady(false); return; }
      context.configure({device: engine.getDevice(), format: navigator.gpu.getPreferredCanvasFormat(),
        alphaMode: "opaque", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC});
      target = { engine, context };
      virtualGpuContextRef.current = target;
    }
    const render = () => {
      let rendered = false;
      const interactiveLiveRange = dpRoiInteractiveRef.current && gpuImage.rangeMode === "gpu";
      if (!interactiveLiveRange && vmin != null && vmax != null) {
        rendered = engine.renderPanelSlotsDirectToCanvas(
          [gpuImage.slot], { vmin, vmax }, viScaleMode === "log", target.context,
          { width: shapeCols, height: shapeRows, panelCount: 1, cols: 1, rows: 1,
            gap: 0, bgRgb: 0,
            transforms: [{ zoom: viZoom, panX: viPanX, panY: viPanY }], smooth: viSmooth },
        );
      } else if (gpuImage.rangeMode === "gpu") {
        rendered = engine.renderSlotDirectWithGpuRangeToCanvas(
          gpuImage.slot, viVminPct, viVmaxPct, viScaleMode === "log", target.context,
          { width: shapeCols, height: shapeRows, bgRgb: 0,
            transform: { zoom: viZoom, panX: viPanX, panY: viPanY }, smooth: viSmooth },
        );
      }
      return rendered;
    };
    viGpuRenderNowRef.current = render;
    virtualGpuCaptureRef.current = () => captureGpuCanvas(engine.getDevice(), target.context, render);
    setViGpuRetainedReady(render());
    return () => {
      if (viGpuRenderNowRef.current === render) viGpuRenderNowRef.current = null;
    };
  }, [
    activeViSource,
    compareMode,
    streaming,
    displayedVirtualImageBytes,
    shapeRows,
    shapeCols,
    viGpuVersion,
    viDisplayLut,
    viDisplayLutKey,
    viVminPct,
    viVmaxPct,
    viScaleMode,
    traitViVmin,
    traitViVmax,
    viPercentiles,
    viZoom,
    viPanX,
    viPanY,
    viSmooth,
    viDetail,
    model,
    setViVminPct,
    setViVmaxPct,
  ]);

  const paintViCanvas = (dirtyRows?: [first: number, last: number]) => {
    if (!liveImage && !compareMode && !viDetail && viGpuImageRef.current?.source === activeViSource && viGpuRetainedReady) return;
    const offscreen = viOffscreenRef.current;
    if (!offscreen || !virtualCanvasRef.current) return;
    const canvas = virtualCanvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const markOrigin = () => {
      const label = viPhaseOriginLabelRef.current;
      const origin = viOffscreenPhaseOriginRef.current;
      if (label && label.textContent !== origin) label.textContent = origin;
    };
    const pixels = viImageDataRef.current;
    if (dirtyRows && viZoom === 1 && viPanX === 0 && viPanY === 0
        && pixels?.width === canvas.width && pixels.height === canvas.height) {
      // The matching canvas already holds the other rows. Update this strip
      // directly at native resolution without copying the entire display.
      const [first, last] = dirtyRows;
      if (last > first) ctx.putImageData(pixels, 0, 0, 0, first, canvas.width, last - first);
      markOrigin();
      return;
    }
    ctx.imageSmoothingEnabled = viSmooth;
    if (viSmooth) ctx.imageSmoothingQuality = "high";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    // pan is in scan positions, as the pointer overlay is; a k x canvas moves k pixels per position
    const transform = upsampledTransform(viPanX, viPanY, viZoom, viFactor);
    ctx.translate(transform.translateX, transform.translateY);
    ctx.scale(transform.scale, transform.scale);
    // The image always fills the canvas: when the upsample factor changes (Direct 3x to BF 1x at a scan start) the
    // cached image can be at the other size for a frame, and drawn at its own size a 512 image sat in a third of a
    // 1536 canvas, then jumped to full size.
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
    ctx.restore();
    markOrigin();
  };
  React.useLayoutEffect(() => paintViCanvas(),
    [activeViSource, streaming, compareMode, viDetail, viFactor, viGpuRetainedReady, viOffscreenVersion, viZoom, viPanX, viPanY, viSmooth]);
  // What one animation frame draws while positions arrive: the detector image as it is now.
  drawLiveImageRef.current = streaming && !compareMode && !hoverPresetImage ? () => drawViOffscreen(true) : null;

  // Compute FFT (GPU-resident via GPUFftDisplayEngine when docked & ready; CPU/2D fallback otherwise)
  const fftSpectrumRef = React.useRef<{ real: Float32Array; imag: Float32Array;
    width: number; height: number; pixelSize: number; hasGaps: boolean } | null>(null);
  const fftRunSeqRef = React.useRef(0);
  const [fftVersion, setFftVersion] = React.useState(0);

  React.useEffect(() => {
    if (!showFft) {
      setFftGpuActive(false);
      fftGpuInputKeyRef.current = "";
      return;
    }
    const fftEngine = fftGpuEngineRef.current;
    const cmapEngine = viGpuColormapRef.current;
    const gpuCanvas = fftGpuCanvasRef.current;
    if (!fftDocked || !fftGpuReady || !fftEngine || !fftEngine.isReady() || !cmapEngine || !gpuCanvas) {
      setFftGpuActive(false);
      return;
    }
    if (!rawVirtualImageRef.current || rawVirtualImageRef.current.length !== shapeCols * shapeRows) {
      return;
    }

    let ctxTarget = fftGpuContextRef.current;
    if (!ctxTarget || ctxTarget.engine !== cmapEngine || ctxTarget.w !== fftRenderWidth || ctxTarget.h !== fftRenderHeight) {
      unconfigureGpuContext(ctxTarget?.context);
      const context = cmapEngine.configureCanvas(gpuCanvas, fftRenderWidth, fftRenderHeight);
      if (!context) {
        setFftGpuActive(false);
        return;
      }
      ctxTarget = { engine: cmapEngine, context, w: fftRenderWidth, h: fftRenderHeight };
      fftGpuContextRef.current = ctxTarget;
    }

    const cropCenterRow = localViRoiCenterRow ?? viRoiCenterRow;
    const cropCenterCol = localViRoiCenterCol ?? viRoiCenterCol;
    const inputKey = [
      rawVirtualImageVersionRef.current,
      viGpuVersion,
      activeViSource,
      shapeCols,
      shapeRows,
      roiFftActive ? `${viRoiMode}:${Math.round(cropCenterRow * 10) / 10},${Math.round(cropCenterCol * 10) / 10},${viRoiRadius},${viRoiWidth}x${viRoiHeight}` : "full",
      fftWindow ? "win" : "nowin",
      unvisited?.length ?? 0,
    ].join("|");

    const lutName = COLORMAPS[fftColormap] ? fftColormap : "inferno";
    const lut = COLORMAPS[lutName] || COLORMAPS.inferno;
    const fftOpts: Omit<FftDisplayOptions, "srcWidth" | "srcHeight" | "fftWidth" | "fftHeight"> = {
      canvasW: fftRenderWidth,
      canvasH: fftRenderHeight,
      hannWindow: fftWindow,
      logScale: fftScaleMode === "log",
      autoContrast: fftAuto,
      dcMaskRadius: 1,
      smooth: false,
      bgRgb: 0,
      zoom: fftZoom,
      panX: fftPanX,
      panY: fftPanY,
      vminPct: fftVminPct,
      vmaxPct: fftVmaxPct,
      lutName,
      lut,
    };

    const sync2dFallback = (allowOffscreenSync: boolean) => {
      const fallbackCanvas = fftCanvasRef.current;
      const fallbackCtx = fallbackCanvas?.getContext("2d");
      if (fallbackCanvas && fallbackCtx) {
        fallbackCtx.imageSmoothingEnabled = false;
        fallbackCtx.clearRect(0, 0, fallbackCanvas.width, fallbackCanvas.height);
        fallbackCtx.drawImage(gpuCanvas, 0, 0, fallbackCanvas.width, fallbackCanvas.height);
      }
      if (allowOffscreenSync && fftZoom === 1 && fftPanX === 0 && fftPanY === 0) {
        const off = fftOffscreenRef.current ?? (fftOffscreenRef.current = document.createElement("canvas"));
        if (off.width !== gpuCanvas.width || off.height !== gpuCanvas.height) {
          off.width = gpuCanvas.width;
          off.height = gpuCanvas.height;
          fftImageDataRef.current = null;
        }
        const offCtx = off.getContext("2d");
        if (offCtx) {
          offCtx.imageSmoothingEnabled = false;
          offCtx.clearRect(0, 0, off.width, off.height);
          offCtx.drawImage(gpuCanvas, 0, 0, off.width, off.height);
        }
      }
    };

    const scheduleRangeReadback = () => {
      const token = ++fftRangeTokenRef.current;
      void fftEngine.readRangeAndHistAsync().then((res) => {
        if (!res || token !== fftRangeTokenRef.current) return;
        setFftHistogramData(null);
        setFftHistogramBins(res.bins);
        setFftDataMin(res.displayMin);
        setFftDataMax(res.displayMax);
        setFftStats([res.displayMin, res.displayMin, res.displayMax, 0]);
      }).catch(() => {});
    };

    const scaleKey = `${fftScaleMode}|${fftAuto}`;
    if (fftGpuInputKeyRef.current !== inputKey) {
      const slotSrc = viSlotSourceBufferRef.current;
      const canUseSlotBuffer = !roiFftActive
        && slotSrc !== null
        && slotSrc.source === activeViSource
        && slotSrc.width === shapeCols
        && slotSrc.height === shapeRows
        && (!unvisited || unvisited.length === 0);

      let dims: { fftW: number; fftH: number } | null = null;
      let hasGaps = false;
      let origCropW = 0;
      let origCropH = 0;

      if (canUseSlotBuffer && slotSrc) {
        dims = fftEngine.computeFromBufferAndRender(
          ctxTarget.context,
          slotSrc.buffer,
          shapeCols,
          shapeRows,
          fftOpts,
        );
      } else {
        let srcData = rawVirtualImageRef.current;
        let srcW = shapeCols;
        let srcH = shapeRows;
        if (roiFftActive) {
          const crop = cropMaskedRegion(srcData, shapeCols, shapeRows, {
            row: cropCenterRow,
            col: cropCenterCol,
            shape: viRoiMode === "rect" ? "rectangle" : viRoiMode,
            radius: viRoiRadius,
            width: viRoiWidth,
            height: viRoiHeight,
          });
          if (crop) {
            srcData = crop.cropped;
            srcW = crop.cropW;
            srcH = crop.cropH;
            origCropW = crop.cropW;
            origCropH = crop.cropH;
          }
        }
        let cleanData = srcData;
        for (let i = 0; i < srcData.length; i++) {
          if (!Number.isFinite(srcData[i])) {
            if (cleanData === srcData) cleanData = srcData.slice();
            cleanData[i] = 0;
            hasGaps = true;
          }
        }
        dims = fftEngine.computeAndRender(ctxTarget.context, cleanData, srcW, srcH, fftOpts);
      }

      if (!dims) {
        setFftGpuActive(false);
        return;
      }
      fftGpuInputKeyRef.current = inputKey;
      fftGpuScaleKeyRef.current = scaleKey;
      fftMagCacheRef.current = null;
      fftSpectrumRef.current = {
        real: new Float32Array(0),
        imag: new Float32Array(0),
        width: dims.fftW,
        height: dims.fftH,
        pixelSize,
        hasGaps,
      };
      if (origCropW > 0) {
        setFftCropDims({ cropWidth: origCropW, cropHeight: origCropH, fftWidth: dims.fftW, fftHeight: dims.fftH });
      } else if (dims.fftW !== shapeCols || dims.fftH !== shapeRows) {
        setFftCropDims({ cropWidth: shapeCols, cropHeight: shapeRows, fftWidth: dims.fftW, fftHeight: dims.fftH });
      } else {
        setFftCropDims(null);
      }
      setFftGpuActive(true);
      setFftVersion(v => v + 1);
      sync2dFallback(true);
      scheduleRangeReadback();
      return;
    }

    const recomputeRange = fftGpuScaleKeyRef.current !== scaleKey;
    if (recomputeRange) fftGpuScaleKeyRef.current = scaleKey;
    const rendered = fftEngine.renderOnly(ctxTarget.context, fftOpts, recomputeRange);
    if (!rendered) {
      setFftGpuActive(false);
      return;
    }
    setFftGpuActive(true);
    if (recomputeRange) {
      scheduleRangeReadback();
    }
    if (fftRetainTimerRef.current) {
      window.clearTimeout(fftRetainTimerRef.current);
      fftRetainTimerRef.current = 0;
    }
    if (!isDraggingFFT) {
      sync2dFallback(recomputeRange);
    } else {
      fftRetainTimerRef.current = window.setTimeout(() => {
        fftRetainTimerRef.current = 0;
        const currentCanvas = fftGpuCanvasRef.current;
        const currentCtx = fftGpuContextRef.current;
        if (currentCanvas && currentCtx && fftEngine.isReady()) {
          if (fftEngine.renderOnly(currentCtx.context, fftOpts, false)) {
            sync2dFallback(false);
          }
        }
      }, 80);
    }
  }, [
    showFft, fftDocked, fftGpuReady, shapeRows, shapeCols, pixelSize, activeViSource, displayedVirtualImageBytes,
    viGpuVersion, roiFftActive, viRoiMode, viRoiCenterRow, viRoiCenterCol, localViRoiCenterRow, localViRoiCenterCol,
    viRoiRadius, viRoiWidth, viRoiHeight, fftWindow, unvisited, fftColormap, fftScaleMode, fftAuto, fftZoom, fftPanX,
    fftPanY, fftVminPct, fftVmaxPct, fftRenderWidth, fftRenderHeight, isDraggingFFT, setFftCropDims, setFftGpuActive,
  ]);

  React.useEffect(() => {
    if (!rawVirtualImageRef.current || !showFft) { setFftCropDims(null); return; }
    if (fftDocked && fftGpuReady && fftGpuEngineRef.current?.isReady() && fftGpuCanvasRef.current) return;
    const runSeq = ++fftRunSeqRef.current;
    let cancelled = false;
    let width = shapeCols;
    let height = shapeRows;
    let sourceData = rawVirtualImageRef.current;
    if (sourceData.length !== width * height) return;
    let origCropW = 0, origCropH = 0;

    // ROI FFT: crop virtual image to VI ROI region and pre-pad to power-of-2.
    // Use localViRoiCenter* (updated immediately on drag) instead of the synced
    // model traits, which lag by one comm roundtrip after a compound trait write.
    // Without this, FFT visibly stalls during rapid VI ROI drag.
    if (roiFftActive) {
      const cropCenterRow = localViRoiCenterRow ?? viRoiCenterRow;
      const cropCenterCol = localViRoiCenterCol ?? viRoiCenterCol;
      // A circle keeps only the pixels inside it; square and rect keep their whole box.
      const crop = cropMaskedRegion(sourceData, shapeCols, shapeRows, {
        row: cropCenterRow, col: cropCenterCol, shape: viRoiMode === "rect" ? "rectangle" : viRoiMode,
        radius: viRoiRadius, width: viRoiWidth, height: viRoiHeight,
      });
      if (crop) {
        origCropW = crop.cropW;
        origCropH = crop.cropH;
        // Apply Hann window to crop at native dimensions BEFORE zero-padding
        if (fftWindow) applyHannWindow2D(crop.cropped, crop.cropW, crop.cropH);
        const padW = nextPow2(crop.cropW);
        const padH = nextPow2(crop.cropH);
        sourceData = zeroPadTopLeft(crop.cropped, crop.cropW, crop.cropH, padW, padH);
        width = padW;
        height = padH;
      }
    }

    // Window the full image at its native size, as the ROI crop is, then pre-pad non-power-of-2 images so fft2d
    // doesn't truncate frequency data. The window works on a copy: the raw virtual image is shared.
    if (!roiFftActive) {
      if (fftWindow) {
        sourceData = sourceData.slice();
        applyHannWindow2D(sourceData, width, height);
      }
      const padW = nextPow2(width);
      const padH = nextPow2(height);
      if (padW !== width || padH !== height) {
        sourceData = zeroPadTopLeft(sourceData, width, height, padW, padH);
        width = padW;
        height = padH;
      }
    }

    const fftW = width, fftH = height;
    const commitFft = (real: Float32Array, imag: Float32Array, hasGaps: boolean) => {
      if (cancelled || runSeq !== fftRunSeqRef.current) return;
      if (real.length !== fftW * fftH || imag.length !== real.length) return;
      fftSpectrumRef.current = { real, imag, width: fftW, height: fftH, pixelSize, hasGaps };
      if (origCropW > 0) {
        setFftCropDims({ cropWidth: origCropW, cropHeight: origCropH, fftWidth: fftW, fftHeight: fftH });
      } else if (fftW !== shapeCols || fftH !== shapeRows) {
        setFftCropDims({ cropWidth: shapeCols, cropHeight: shapeRows, fftWidth: fftW, fftHeight: fftH });
      } else {
        setFftCropDims(null);
      }
      setFftVersion(version => version + 1);
    };
    // The worker shifts its spectrum itself; the WebGPU spectrum is shifted here.
    const transform = async () => {
      const real = sourceData.slice();
      let hasGaps = false;
      // A sparse scan masks its unvisited pixels in the viewer. Zero them only for the FFT.
      for (let index = 0; index < real.length; index++) {
        if (!Number.isFinite(real[index])) {
          real[index] = 0;
          hasGaps = true;
        }
      }
      const imag = new Float32Array(real.length);
      const gpuFft = gpuReady ? gpuFFTRef.current : null;
      if (!gpuFft) {
        const result = await fft2dAsync(real, imag, fftW, fftH, false);
        commitFft(result.real, result.imag, hasGaps);
        return;
      }
      const spectrum = await gpuFft.fft2D(real, imag, fftW, fftH, false);
      if (cancelled || runSeq !== fftRunSeqRef.current) return;
      fftshift(spectrum.real, fftW, fftH);
      fftshift(spectrum.imag, fftW, fftH);
      commitFft(spectrum.real, spectrum.imag, hasGaps);
    };
    // A failed transform (a lost device) keeps the last spectrum on screen.
    const timer = window.setTimeout(() => {
      transform().catch(error => console.error("[Show4DSTEM] FFT failed", error));
    }, 16);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [displayedVirtualImageBytes, shapeRows, shapeCols, pixelSize, gpuReady, fftGpuReady, fftDocked, showFft, roiFftActive, viRoiMode, viRoiCenterRow, viRoiCenterCol, localViRoiCenterRow, localViRoiCenterCol, viRoiRadius, viRoiWidth, viRoiHeight, fftWindow]);

  // Expensive: FFT magnitude + histogram + colormap → cached offscreen canvas (CPU/inset fallback)
  React.useEffect(() => {
    const spectrum = fftSpectrumRef.current;
    if (!showFft || !spectrum || (fftDocked && fftGpuActiveRef.current)) return;
    if (spectrum.real.length === 0 || spectrum.imag.length === 0) return;
    // Keep the last spectrum at its own dimensions while a differently shaped scan starts.
    const { width, height, real, imag } = spectrum;
    const lut = COLORMAPS[fftColormap] || COLORMAPS.inferno;

    // Compute magnitude with scale mode
    let magnitude = fftMagnitudeRef.current;
    if (!magnitude || magnitude.length !== real.length) {
      magnitude = new Float32Array(real.length);
      fftMagnitudeRef.current = magnitude;
    }
    // Cache raw magnitude for peak-snap before applying scale transform
    let rawMag = fftMagCacheRef.current;
    if (!rawMag || rawMag.length !== real.length) {
      rawMag = new Float32Array(real.length);
      fftMagCacheRef.current = rawMag;
    }
    computeMagnitude(real, imag, rawMag);
    for (let i = 0; i < rawMag.length; i++) {
      magnitude[i] = fftScaleMode === "log" ? Math.log1p(rawMag[i]) : rawMag[i];
    }

    let displayMin: number, displayMax: number;
    if (fftAuto) {
      ({ min: displayMin, max: displayMax } = autoEnhanceFFT(magnitude, width, height));
    } else {
      ({ min: displayMin, max: displayMax } = findDataRange(magnitude));
    }
    setFftHistogramBins(null);
    setFftDataMin(displayMin);
    setFftDataMax(displayMax);
    const magStats = computeStats(magnitude);
    setFftStats([magStats.mean, displayMin, displayMax, magStats.std]);
    setFftHistogramData(magnitude.slice());

    // Render to offscreen canvas
    let offscreen = fftOffscreenRef.current;
    if (!offscreen) { offscreen = document.createElement("canvas"); fftOffscreenRef.current = offscreen; }
    if (offscreen.width !== width || offscreen.height !== height) {
      offscreen.width = width; offscreen.height = height; fftImageDataRef.current = null;
    }
    const offCtx = offscreen.getContext("2d");
    if (!offCtx) return;
    let imgData = fftImageDataRef.current;
    if (!imgData) { imgData = offCtx.createImageData(width, height); fftImageDataRef.current = imgData; }

    const { vmin, vmax } = sliderRange(displayMin, displayMax, fftVminPct, fftVmaxPct);
    applyColormap(magnitude, imgData.data, lut, vmin, vmax);
    offCtx.putImageData(imgData, 0, 0);
    setFftOffscreenVersion(version => version + 1);
  }, [showFft, fftDocked, fftVersion, fftScaleMode, fftAuto, fftVminPct, fftVmaxPct, fftColormap]);

  // The docked canvas is recreated after returning from the inset. Repaint it from the cached spectrum.
  React.useLayoutEffect(() => {
    if (!fftCanvasRef.current || fftGpuActiveRef.current) return;
    const canvas = fftCanvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const offscreen = fftOffscreenRef.current;
    if (!offscreen) { ctx.clearRect(0, 0, canvas.width, canvas.height); return; }
    const fftW = offscreen.width;
    const fftH = offscreen.height;
    const canvasW = canvas.width;
    const canvasH = canvas.height;
    // Stretch offscreen to fill canvas via the 9-arg drawImage form: ROI FFT crops produce a
    // small offscreen (e.g. 64×64) that would otherwise blit at native size in the corner.
    // Nearest neighbour keeps each FFT pixel a sharp block, as the pixelated canvas style does.
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvasW, canvasH);
    ctx.save();
    ctx.translate(fftPanX, fftPanY);
    ctx.scale(fftZoom, fftZoom);
    ctx.drawImage(offscreen, 0, 0, fftW, fftH, 0, 0, canvasW, canvasH);
    ctx.restore();
  }, [fftDocked, fftOffscreenVersion, fftZoom, fftPanX, fftPanY, fftRenderWidth, fftRenderHeight, shapeCols, shapeRows]);

  // Render FFT overlay with d-spacing crosshair marker
  React.useEffect(() => {
    if (!fftOverlayRef.current) return;
    const canvas = fftOverlayRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // D-spacing crosshair marker
    if (fftClickInfo && showFft && fftSpectrumRef.current) {
      const { width: fftW, height: fftH } = fftSpectrumRef.current;
      ctx.save();
      // Forward mapping: image col/row → canvas x/y (matches stretched drawImage).
      const screenX = fftPanX + fftZoom * (fftClickInfo.col * canvas.width / fftW);
      const screenY = fftPanY + fftZoom * (fftClickInfo.row * canvas.height / fftH);
      const overlayScale = Math.max(1, Math.min(canvas.width, canvas.height) / Math.max(1, Math.min(viCanvasWidth, viCanvasHeight)));
      ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
      ctx.shadowColor = "rgba(0, 0, 0, 0.6)";
      ctx.shadowBlur = 2 * overlayScale;
      ctx.lineWidth = Math.max(1.5, 1.5 * overlayScale);
      // Scale crosshair size relative to HiDPI display pixels (never blurry 48px scan text).
      const armLength = 8 * overlayScale;
      const gap = 3 * overlayScale;
      const dotRadius = 4 * overlayScale;
      ctx.beginPath();
      ctx.moveTo(screenX - armLength, screenY); ctx.lineTo(screenX - gap, screenY);
      ctx.moveTo(screenX + gap, screenY); ctx.lineTo(screenX + armLength, screenY);
      ctx.moveTo(screenX, screenY - armLength); ctx.lineTo(screenX, screenY - gap);
      ctx.moveTo(screenX, screenY + gap); ctx.lineTo(screenX, screenY + armLength);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(screenX, screenY, dotRadius, 0, Math.PI * 2);
      ctx.stroke();
      if (fftClickInfo.dSpacing != null) {
        const label = `d = ${formatDSpacing(fftClickInfo.dSpacing, scanUnit)}`;
        const fontSize = Math.max(10, Math.round(12 * overlayScale));
        ctx.font = `bold ${fontSize}px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif`;
        ctx.fillStyle = "white";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(label, screenX + armLength + 4 * overlayScale, screenY - gap);
      }
      ctx.restore();
    }
  }, [fftDocked, fftZoom, fftPanX, fftPanY, showFft, fftClickInfo, scanUnit, fftVersion, fftRenderWidth, fftRenderHeight, viCanvasWidth, viCanvasHeight, shapeCols, shapeRows]);

  // Clear FFT click info when virtual image changes (scan position, VI ROI, etc.)
  React.useEffect(() => {
    setFftClickInfo(null);
  }, [displayedVirtualImageBytes]);

  // ─────────────────────────────────────────────────────────────────────────
  // High-DPI Scale Bar UI Overlays
  // ─────────────────────────────────────────────────────────────────────────
  
  // DP scale bar + crosshair + ROI overlay + profile line (high-DPI)
  const drawDpUi = React.useCallback((center?: [number, number]) => {
    center ??= dpRoiInteractiveRef.current ? roiCenterPendingRef.current ?? undefined : undefined;
    // Read the same pending radii as mask construction, including repaints
    // caused by zoom/exposure while a handle is held. React commits on release.
    const outer = dpRoiInteractiveRef.current ? roiRadiusPendingRef.current ?? roiRadius : roiRadius;
    const inner = dpRoiInteractiveRef.current ? roiRadiusInnerPendingRef.current ?? roiRadiusInner : roiRadiusInner;
    if (!dpUiRef.current) return;
    const canvas = dpUiRef.current;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
    // Draw scale bar first when enabled.
    const kUnit = kCalibrated ? kPixelUnit : "px";
    if (showScaleBar) drawScaleBarHiDPI(canvas, DPR, dpZoom, kPixelSize || 1, kUnit, detCols);
    // Draw detector ROI only when the displayed virtual image is produced from
    // the live detector mask. Precomputed DPC/direct ptychography maps are static products, so
    // showing the BF/ADF circle there is misleading.
    if (roiVirtualDetectorActive) {
      if (roiMode === "point") {
        drawDpCrosshairHiDPI(dpUiRef.current, DPR, center?.[1] ?? localKCol, center?.[0] ?? localKRow, dpZoom, dpPanX, dpPanY, detCols, detRows, isDraggingDP, roiColors);
      } else {
        drawRoiOverlayHiDPI(
          dpUiRef.current, DPR, roiMode,
          center?.[1] ?? localKCol, center?.[0] ?? localKRow, outer, inner, roiWidth, roiHeight,
          dpZoom, dpPanX, dpPanY, detCols, detRows,
          isDraggingDP, isDraggingResize, isDraggingResizeInner, isHoveringResize, isHoveringResizeInner,
          roiColors
        );
      }
    }

    if (profileActive && profilePoints.length > 0) {
      drawProfileOverlay(canvas, DPR, profilePoints, profileWidth, dpZoom, dpPanX, dpPanY, detCols, detRows, themeColors.accent);
    }
    if (showMaskedPixels && maskedPixels?.length) {
      drawMaskedPixelsHiDPI(canvas, DPR, maskedPixels, dpZoom, dpPanX, dpPanY, detCols, detRows);
    }

    // Colorbar overlay: uses cached vmin/vmax from the expensive DP offscreen effect
    if (showDpColorbar) {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.save();
        ctx.scale(DPR, DPR);
        const cssW = canvas.width / DPR;
        const cssH = canvas.height / DPR;
        const lut = COLORMAPS[dpColormap] || COLORMAPS.inferno;
        drawColorbar(ctx, cssW, cssH, lut, dpColorbarVminRef.current, dpColorbarVmaxRef.current, dpScaleMode === "log");
        ctx.restore();
      }
    }
  }, [roiVirtualDetectorActive, dpZoom, dpPanX, dpPanY, kPixelSize, kPixelUnit, kCalibrated, detRows, detCols, roiMode, roiRadius, roiRadiusInner, roiWidth, roiHeight, localKCol, localKRow, isDraggingDP, isDraggingResize, isDraggingResizeInner, isHoveringResize, isHoveringResizeInner,
      profileActive, profilePoints, profileWidth, themeColors, showDpColorbar, showScaleBar, dpColormap, dpScaleMode, dpVminPct, dpVmaxPct, canvasSize, roiColors, DPR, showMaskedPixels, maskedPixels]);
  drawDpUiRef.current = drawDpUi;
  React.useEffect(() => drawDpUi(), [drawDpUi]);
  
  // VI scale bar + crosshair + ROI + profile lines (high-DPI)
  const paintViUi = React.useCallback(() => {
    if (!viUiRef.current) return;
    const canvas = viUiRef.current;
    const ctx = canvas.getContext("2d");
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
    // Draw scale bar first when enabled.
    if (showScaleBar) drawScaleBarHiDPI(canvas, DPR, viZoom, pixelSize || 1, scanUnit, shapeCols);
    // Draw crosshair only when ROI is off (ROI replaces the crosshair)
    if (!viRoiMode || viRoiMode === "off") {
      const livePos = scanPositionLiveRef.current;
      const drawRow = !visitProbeKey && isDraggingVI && livePos ? livePos[0] : localPosRow;
      const drawCol = !visitProbeKey && isDraggingVI && livePos ? livePos[1] : localPosCol;
      drawViPositionMarker(viUiRef.current, DPR, drawRow, drawCol, viZoom, viPanX, viPanY, shapeCols, shapeRows, isDraggingVI);
    } else {
      drawViRoiOverlayHiDPI(
        viUiRef.current, DPR, viRoiMode,
        localViRoiCenterRow, localViRoiCenterCol, viRoiRadius || 5, viRoiWidth || 10, viRoiHeight || 10,
        viZoom, viPanX, viPanY, shapeCols, shapeRows,
        isDraggingViRoi, isDraggingViRoiResize, isHoveringViRoiResize
      );
    }
    if (viProfileActive && viProfilePoints.length > 0) {
      drawProfileOverlay(canvas, DPR, viProfilePoints, 1, viZoom, viPanX, viPanY, shapeCols, shapeRows, themeColors.accent);
    }
  }, [viZoom, viPanX, viPanY, pixelSize, scanUnit, showScaleBar, shapeRows, shapeCols, localPosRow, localPosCol, visitProbeKey, isDraggingVI,
      viRoiMode, localViRoiCenterRow, localViRoiCenterCol, viRoiRadius, viRoiWidth, viRoiHeight,
      isDraggingViRoi, isDraggingViRoiResize, isHoveringViRoiResize, viProfileActive, viProfilePoints, themeColors.accent, DPR]);
  drawViUiNowRef.current = paintViUi;
  React.useEffect(() => {
    paintViUi();
  }, [paintViUi, compareMode, viCanvasSize]);

  // A drag and the stream can both change a profile. Only the latest pending
  // sample needs a GPU submission, and a retired image cannot update its replacement.
  const profileSource = liveScan ?? streamSourceIds[frameIdx] ?? String(frameIdx);
  useProfileSamples(profilePoints, displayedDpBytes, detRows, detCols, profileWidth, profileSource, setProfileData);
  useProfileSamples(viProfilePoints, displayedVirtualImageBytes, shapeRows, shapeCols, 1,
    `${profileSource}:${activeViSource}`, setViProfileData);
  React.useEffect(() => {
    if (profilePoints.length === 2 && displayedDpBytes) setProfileActive(true);
  }, [profilePoints, displayedDpBytes]);

  // ── Profile sparkline rendering ──
  React.useEffect(() => {
    const canvas = profileCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let distance: { total: number; unit: string } | null = null;
    if (profilePoints.length === 2) {
      const colDelta = profilePoints[1].col - profilePoints[0].col;
      const rowDelta = profilePoints[1].row - profilePoints[0].row;
      const lengthPx = Math.sqrt(colDelta * colDelta + rowDelta * rowDelta);
      distance = kCalibrated && kPixelSize > 0
        ? { total: lengthPx * kPixelSize, unit: unitSymbol(kPixelUnit) }
        : { total: lengthPx, unit: "px" };
    }
    const painted = drawProfileSparkline(canvas, ctx, canvasSize, profileHeight, profileData, distance,
      "Click two points on the DP to draw a profile", themeInfo.theme === "dark", themeColors.accent);
    profileBaseImageRef.current = painted?.base ?? null;
    profileLayoutRef.current = painted?.layout ?? null;
  }, [profileData, profilePoints, kPixelSize, kCalibrated, themeInfo.theme, themeColors.accent, canvasSize, profileHeight]);

  // DP Profile hover handlers
  const handleProfileMouseMove = React.useCallback((event: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = profileCanvasRef.current;
    const base = profileBaseImageRef.current;
    const layout = profileLayoutRef.current;
    if (!canvas || !base || !layout || !profileData) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    drawProfileHover(ctx, base, layout, profileData, event.clientX - canvas.getBoundingClientRect().left,
      themeInfo.theme === "dark", themeColors.accent);
  }, [profileData, themeInfo.theme, themeColors.accent]);

  const handleProfileMouseLeave = React.useCallback(() => {
    restoreProfileBase(profileCanvasRef.current, profileBaseImageRef.current);
  }, []);

  // DP Profile resize handlers
  React.useEffect(() => {
    if (!isResizingProfile) return;
    const handleMouseMove = (event: MouseEvent) => {
      if (!profileResizeStart.current) return;
      const deltaY = event.clientY - profileResizeStart.current.startY;
      const newHeight = Math.max(40, Math.min(300, profileResizeStart.current.startHeight + deltaY));
      setProfileHeight(newHeight);
    };
    const handleMouseUp = () => {
      setIsResizingProfile(false);
      profileResizeStart.current = null;
    };
    document.addEventListener("pointermove", handleMouseMove);
    document.addEventListener("pointerup", handleMouseUp);
    document.addEventListener("pointercancel", handleMouseUp);
    return () => {
      document.removeEventListener("pointermove", handleMouseMove);
      document.removeEventListener("pointerup", handleMouseUp);
      document.removeEventListener("pointercancel", handleMouseUp);
    };
  }, [isResizingProfile]);

  // ── VI Profile sparkline rendering ──
  React.useEffect(() => {
    const canvas = viProfileCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let distance: { total: number; unit: string } | null = null;
    if (viProfilePoints.length === 2 && pixelSize > 0) {
      const colDelta = viProfilePoints[1].col - viProfilePoints[0].col;
      const rowDelta = viProfilePoints[1].row - viProfilePoints[0].row;
      const lengthPx = Math.sqrt(colDelta * colDelta + rowDelta * rowDelta);
      distance = { total: lengthPx * pixelSize, unit: unitSymbol(scanUnit) };
    }
    const painted = drawProfileSparkline(canvas, ctx, viCanvasWidth, viProfileHeight, viProfileData, distance,
      "Click two points on the VI to draw a profile", themeInfo.theme === "dark", themeColors.accent);
    viProfileBaseImageRef.current = painted?.base ?? null;
    viProfileLayoutRef.current = painted?.layout ?? null;
  }, [viProfileData, viProfilePoints, pixelSize, scanUnit, themeInfo.theme, themeColors.accent, viCanvasWidth, viProfileHeight]);

  // VI Profile hover handlers
  const handleViProfileMouseMove = React.useCallback((event: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = viProfileCanvasRef.current;
    const base = viProfileBaseImageRef.current;
    const layout = viProfileLayoutRef.current;
    if (!canvas || !base || !layout || !viProfileData) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    drawProfileHover(ctx, base, layout, viProfileData, event.clientX - canvas.getBoundingClientRect().left,
      themeInfo.theme === "dark", themeColors.accent);
  }, [viProfileData, themeInfo.theme, themeColors.accent]);

  const handleViProfileMouseLeave = React.useCallback(() => {
    restoreProfileBase(viProfileCanvasRef.current, viProfileBaseImageRef.current);
  }, []);

  // VI Profile resize handlers
  React.useEffect(() => {
    if (!isResizingViProfile) return;
    const handleMouseMove = (event: MouseEvent) => {
      if (!viProfileResizeStart.current) return;
      const deltaY = event.clientY - viProfileResizeStart.current.startY;
      const newHeight = Math.max(40, Math.min(300, viProfileResizeStart.current.startHeight + deltaY));
      setViProfileHeight(newHeight);
    };
    const handleMouseUp = () => {
      setIsResizingViProfile(false);
      viProfileResizeStart.current = null;
    };
    document.addEventListener("pointermove", handleMouseMove);
    document.addEventListener("pointerup", handleMouseUp);
    document.addEventListener("pointercancel", handleMouseUp);
    return () => {
      document.removeEventListener("pointermove", handleMouseMove);
      document.removeEventListener("pointerup", handleMouseUp);
      document.removeEventListener("pointercancel", handleMouseUp);
    };
  }, [isResizingViProfile]);

  // Generic zoom handler
  const createZoomHandler = (
    setZoom: React.Dispatch<React.SetStateAction<number>>,
    setPanX: React.Dispatch<React.SetStateAction<number>>,
    setPanY: React.Dispatch<React.SetStateAction<number>>,
    viewRef: React.RefObject<{ zoom: number; panX: number; panY: number; raf: number }>,
    canvasRef: React.RefObject<HTMLCanvasElement | null>,
    bounded = false,
  ) => (event: React.WheelEvent<HTMLCanvasElement>) => {
    event.stopPropagation();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mouseX = (event.clientX - rect.left) * (canvas.width / rect.width);
    const mouseY = (event.clientY - rect.top) * (canvas.height / rect.height);
    const view = viewRef.current;
    const zoomFactor = event.deltaY > 0 ? 0.9 : 1.1;
    const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, view.zoom * zoomFactor));
    // Accumulate synchronously against the live ref (handles a burst of trackpad
    // wheel events within one frame correctly), flush to React state once per rAF.
    zoomPanelAt(view, newZoom, mouseX, mouseY, bounded ? canvas : undefined);
    schedulePanelView(view, ({ zoom, panX, panY }) => { setZoom(zoom); setPanX(panX); setPanY(panY); });
  };

  const beginPanelPan = (panel: "dp" | "vi", event: React.PointerEvent<HTMLCanvasElement>) => {
    const view = (panel === "dp" ? dpViewRef : viViewRef).current;
    if (!panelPan[panel].start(event, view, event.currentTarget)) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    event.preventDefault();
    setCursorInfo(null);
  };

  const movePanelPan = (panel: "dp" | "vi", event: PointerEvent | React.PointerEvent<HTMLCanvasElement>) => {
    const pan = panelPan[panel];
    if (!pan.active) return false;
    const [viewRef, setZoom, setX, setY] = panel === "dp"
      ? [dpViewRef, setDpZoom, setDpPanX, setDpPanY] : [viViewRef, setViZoom, setViPanX, setViPanY];
    if (pan.move(event, viewRef.current)) {
      schedulePanelView(viewRef.current, ({ zoom, panX, panY }) => { setZoom(zoom); setX(panX); setY(panY); });
    }
    return true;
  };

  // ─────────────────────────────────────────────────────────────────────────
  // Mouse Handlers
  // ─────────────────────────────────────────────────────────────────────────

  // Helper: convert screen-pixel hit radius to image-pixel radius
  // handleRadius=6 CSS px drawn, hit area ~10 CSS px → convert to image coords
  const dpHitRadius = RESIZE_HIT_AREA_PX * Math.max(detCols, detRows) / canvasSize / dpZoom;
  const activeRoiCenterCol = preview?.frozen && liveDetectorView ? liveDetectorView.centerCol
    : Number.isFinite(localKCol) ? localKCol : roiCenterCol;
  const activeRoiCenterRow = preview?.frozen && liveDetectorView ? liveDetectorView.centerRow
    : Number.isFinite(localKRow) ? localKRow : roiCenterRow;

  // What a press grabs on the detector ROI: the inner half moves it, the outer
  // half and a hit margin past the edge resize it, a ring's inner handle
  // resizes its hole, and the center of a small ROI still moves it
  // (grabDetector). The drawn handle is a 6 px dot, too small to catch by hand
  // on a binned detector.
  const grabDpRoi = (col: number, row: number): DetectorGrab => grabDetector({
    mode: roiMode as DetectorRoiMode,
    centerRow: activeRoiCenterRow,
    centerCol: activeRoiCenterCol,
    pointerRow: row,
    pointerCol: col,
    radius: Number(roiRadius) || 0,
    radiusInner: Number(roiRadiusInner) || 0,
    width: Number(roiWidth) || 0,
    height: Number(roiHeight) || 0,
    hitMargin: dpHitRadius,
  });
  const isNearResizeHandle = (col: number, row: number): boolean =>
    roiVirtualDetectorActive && grabDpRoi(col, row).action === "resize";

  const isNearResizeHandleInner = (col: number, row: number): boolean =>
    roiVirtualDetectorActive && grabDpRoi(col, row).action === "resizeInner";

  // What a press grabs on the scan ROI, with the detector's rules (grabDetector): the
  // inner half moves it, the outer half and a hit margin past the edge resize it.
  const viHitRadius = RESIZE_HIT_AREA_PX * Math.max(shapeRows, shapeCols) / viCanvasSize / viZoom;
  const grabViRoi = (row: number, col: number): DetectorGrab => grabDetector({
    mode: (viRoiMode || "off") as DetectorRoiMode,
    centerRow: localViRoiCenterRow,
    centerCol: localViRoiCenterCol,
    pointerRow: row,
    pointerCol: col,
    radius: viRoiRadius || 5,
    radiusInner: 0,
    width: viRoiWidth || 10,
    height: viRoiHeight || 10,
    hitMargin: viHitRadius,
  });

  // Mouse handlers. imageCol/imageRow are image coordinates where pixel i spans [i, i + 1)
  // (value readout); maskCol/maskRow are the detector mask's, where pixel i is
  // centered at i (ROIs and profile points, which the bilinear sampler reads with
  // the same convention), so a ROI or profile point dropped on a pixel centers on it.
  const getDpImageCoordsFromClient = React.useCallback((clientX: number, clientY: number): { imageCol: number; imageRow: number; maskCol: number; maskRow: number } | null => {
    const canvas = dpOverlayRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const screenX = (clientX - rect.left) * (canvas.width / rect.width);
    const screenY = (clientY - rect.top) * (canvas.height / rect.height);
    return {
      imageCol: (screenX - dpPanX) / dpZoom,
      imageRow: (screenY - dpPanY) / dpZoom,
      maskCol: canvasToMask(screenX, dpZoom, dpPanX),
      maskRow: canvasToMask(screenY, dpZoom, dpPanY),
    };
  }, [dpPanX, dpPanY, dpZoom]);

  const resizeDpRoiFromImagePoint = React.useCallback((col: number, row: number, shiftKey: boolean = false): boolean => {
    const start = resizeStartRef.current;
    if (isDraggingResizeInner && start) {
      const geometry = resizeDetectorFromPointer({
        mode: roiMode as DetectorRoiMode,
        centerRow: activeRoiCenterRow,
        centerCol: activeRoiCenterCol,
        pointerRow: row,
        pointerCol: col,
        start,
        resizeInner: true,
      });
      if (geometry?.radiusInner === undefined) return false;
      sendRoiRadius(geometry.radiusInner, "inner");
      requestCompareViLive();
      return true;
    }

    if (isDraggingResize && start) {
      const geometry = resizeDetectorFromPointer({
        mode: roiMode as DetectorRoiMode,
        centerRow: activeRoiCenterRow,
        centerCol: activeRoiCenterCol,
        pointerRow: row,
        pointerCol: col,
        start,
        preserveAspect: shiftKey,
      });
      if (!geometry) return false;
      if (roiMode === "rect") {
        setRoiWidth(geometry.width! / detectorScaleRef.current);
        setRoiHeight(geometry.height! / detectorScaleRef.current);
      } else {
        sendRoiRadius(geometry.radius!);
      }
      requestCompareViLive();
      return true;
    }

    return false;
  }, [
    activeRoiCenterCol, activeRoiCenterRow, isDraggingResize, isDraggingResizeInner,
    model, requestCompareViLive, roiMode, sendRoiRadius, setRoiHeight, setRoiWidth
  ]);

  const handleDpMouseDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (panelPan.dp.active) return;
    if (isPanelPan(event, dpPanTool)) {
      if (!dpPointerOwner.active) beginPanelPan("dp", event);
      return;
    }
    const coords = getDpImageCoordsFromClient(event.clientX, event.clientY);
    if (!coords || !dpPointerOwner.start(event)) return;
    const { maskCol, maskRow } = coords;
    // Capture the pointer so a fast edge-drag resize keeps receiving move/up
    // events even when the cursor leaves the canvas (#751). Without capture the
    // window listener can miss events and the radius never updates.
    event.currentTarget.setPointerCapture(event.pointerId);
    dpClickStartRef.current = { x: event.clientX, y: event.clientY };

    // When profile mode is active, use profile interactions only
    if (profileActive) {
      if (profilePoints.length === 2) {
        const p0 = profilePoints[0];
        const p1 = profilePoints[1];
        const hitRadius = 10 / dpZoom;
        const d0 = Math.sqrt((maskCol - p0.col) ** 2 + (maskRow - p0.row) ** 2);
        const d1 = Math.sqrt((maskCol - p1.col) ** 2 + (maskRow - p1.row) ** 2);
        if (d0 <= hitRadius || d1 <= hitRadius) {
          setDraggingDpProfileEndpoint(d0 <= d1 ? 0 : 1);
          setIsDraggingDP(false);
          return;
        }
        if (pointToSegmentDistance(maskCol, maskRow, p0.col, p0.row, p1.col, p1.row) <= hitRadius) {
          setIsDraggingDpProfileLine(true);
          dpProfileDragStartRef.current = {
            row: maskRow,
            col: maskCol,
            p0: { row: p0.row, col: p0.col },
            p1: { row: p1.row, col: p1.col },
          };
          setIsDraggingDP(false);
          return;
        }
      }
      setIsDraggingDP(false);
      return;
    }

    if (!roiVirtualDetectorActive) {
      setIsDraggingDP(false);
      setIsDraggingResize(false);
      setIsDraggingResizeInner(false);
      setIsHoveringResize(false);
      setIsHoveringResizeInner(false);
      return;
    }

    beginDpRoiInteraction();

    // A resize remembers the press so the edge follows the pointer from where
    // it was grabbed.
    const pressed = {
      pointerRow: maskRow,
      pointerCol: maskCol,
      radius: roiRadiusPendingRef.current ?? roiRadius,
      radiusInner: roiRadiusInnerPendingRef.current ?? roiRadiusInner,
      width: Number(roiWidth) || 0,
      height: Number(roiHeight) || 0,
    };
    const grab = grabDpRoi(maskCol, maskRow);
    if (grab.action === "resizeInner") {
      resizeStartRef.current = { ...pressed, rows: true, cols: true };
      setIsDraggingResizeInner(true);
      return;
    }
    if (grab.action === "resize") {
      event.preventDefault();
      resizeStartRef.current = { ...pressed, rows: grab.rows, cols: grab.cols };
      setIsDraggingResize(true);
      return;
    }

    setIsDraggingDP(true);
    // If clicking inside the ROI's move zone, drag with offset (grab-and-drag)
    if (grab.action === "move") {
      dpDragOffsetRef.current = { dRow: maskRow - activeRoiCenterRow, dCol: maskCol - activeRoiCenterCol };
      return;
    }
    // Clicking outside the ROI teleports its center to the click position
    dpDragOffsetRef.current = { dRow: 0, dCol: 0 };
    setLocalKCol(maskCol); setLocalKRow(maskRow);
    // Use compound roi_center trait [row, col] - single observer fires in Python
    const { row: newRow, col: newCol } = clampDetectorCenter(
      maskRow,
      maskCol,
      detRows,
      detCols,
    );
    model.set("roi_active", true);
    writeRoiCenterModel(newRow, newCol);
    requestCompareViLive();
  };

  const handleDpMouseMove = (event: PointerEvent | React.PointerEvent<HTMLCanvasElement>) => {
    if (movePanelPan("dp", event)) return;
    const pointerMove = dpPointerOwner.move(event);
    if (pointerMove === "ignore") return;
    if (pointerMove === "release") { handleDpMouseUp(event); return; }
    const coords = getDpImageCoordsFromClient(event.clientX, event.clientY);
    if (!coords) return;
    const { imageCol, imageRow, maskCol, maskRow } = coords;

    // Fast path: skip cursor readout during any active drag, which avoids setCursorInfo re-renders
    const anyDrag = isDraggingDP || isDraggingResize || isDraggingResizeInner
      || draggingDpProfileEndpoint !== null || isDraggingDpProfileLine;
    if (anyDrag && pointerMove !== "drag") return;

    // Cursor readout: look up raw DP value at pixel position
    if (!anyDrag) {
      const pxCol = Math.floor(imageCol);
      const pxRow = Math.floor(imageRow);
      if (pxCol >= 0 && pxCol < detCols && pxRow >= 0 && pxRow < detRows && frameBytes) {
        const usesViRoiDp = viRoiMode && viRoiMode !== "off" && viRoiDpBytes && viRoiDpBytes.byteLength > 0;
        const sourceBytes = usesViRoiDp ? viRoiDpBytes : frameBytes;
        const raw = new Float32Array(sourceBytes.buffer, sourceBytes.byteOffset, sourceBytes.byteLength / 4);
        setCursorInfo({ row: pxRow, col: pxCol, value: raw[pxRow * detCols + pxCol], panel: "DP" });
      } else {
        setCursorInfo(null);
      }
    }

    if (profileActive && profilePoints.length === 2) {
      const p0 = profilePoints[0];
      const p1 = profilePoints[1];
      const hitRadius = 10 / dpZoom;
      const d0 = Math.sqrt((maskCol - p0.col) ** 2 + (maskRow - p0.row) ** 2);
      const d1 = Math.sqrt((maskCol - p1.col) ** 2 + (maskRow - p1.row) ** 2);
      if (draggingDpProfileEndpoint !== null) {
        if (!displayedDpBytes) return;
        const clampedRow = Math.max(0, Math.min(detRows - 1, maskRow));
        const clampedCol = Math.max(0, Math.min(detCols - 1, maskCol));
        const next = [
          draggingDpProfileEndpoint === 0 ? { row: clampedRow, col: clampedCol } : profilePoints[0],
          draggingDpProfileEndpoint === 1 ? { row: clampedRow, col: clampedCol } : profilePoints[1],
        ];
        setProfileLine(next);
        return;
      }
      if (isDraggingDpProfileLine && dpProfileDragStartRef.current) {
        if (!displayedDpBytes) return;
        const next = dragProfileLine(dpProfileDragStartRef.current, maskRow, maskCol, detRows, detCols);
        setProfileLine(next);
        return;
      }
      const nextHoveredEndpoint: 0 | 1 | null = d0 <= hitRadius ? 0 : d1 <= hitRadius ? 1 : null;
      const nextHoverLine = nextHoveredEndpoint === null && pointToSegmentDistance(maskCol, maskRow, p0.col, p0.row, p1.col, p1.row) <= hitRadius;
      setHoveredDpProfileEndpoint(nextHoveredEndpoint);
      setIsHoveringDpProfileLine(nextHoverLine);
      return;
    } else {
      if (hoveredDpProfileEndpoint !== null) setHoveredDpProfileEndpoint(null);
      if (isHoveringDpProfileLine) setIsHoveringDpProfileLine(false);
    }

    // Handle inner resize dragging (annular mode)
    if (roiVirtualDetectorActive && resizeDpRoiFromImagePoint(maskCol, maskRow, event.shiftKey)) {
      return;
    }

    if (!roiVirtualDetectorActive) {
      if (isHoveringResize) setIsHoveringResize(false);
      if (isHoveringResizeInner) setIsHoveringResizeInner(false);
      return;
    }

    // Check hover state for resize handles
    if (!isDraggingDP) {
      setIsHoveringResizeInner(isNearResizeHandleInner(maskCol, maskRow));
      setIsHoveringResize(isNearResizeHandle(maskCol, maskRow));
      return;
    }

    const centerCol = maskCol - dpDragOffsetRef.current.dCol;
    const centerRow = maskRow - dpDragOffsetRef.current.dRow;
    // rAF-coalesced: the overlay center and roi_center update once per frame, with the
    // latest pointer position, in the same render.
    const boundedCol = Math.max(0, Math.min(detCols - 1, centerCol));
    const boundedRow = Math.max(0, Math.min(detRows - 1, centerRow));
    // Area detectors retain subpixel centers; point detectors select one pixel.
    const newCol = roiMode === "point" ? Math.round(boundedCol) : boundedCol;
    const newRow = roiMode === "point" ? Math.round(boundedRow) : boundedRow;
    queueRoiCenter(newRow, newCol);
    requestCompareViLive();
  };

  const handleDpMouseUp = (event: PointerEvent | React.PointerEvent<HTMLCanvasElement>) => {
    if (panelPan.dp.release(event)) return;
    if (!dpPointerOwner.release(event)) return;
    finishDpRoiInteraction();
    if (draggingDpProfileEndpoint !== null || isDraggingDpProfileLine) {
      setDraggingDpProfileEndpoint(null);
      setIsDraggingDpProfileLine(false);
      dpProfileDragStartRef.current = null;
      dpClickStartRef.current = null;
      setIsDraggingDP(false);
      setIsDraggingResize(false);
      setIsDraggingResizeInner(false);
      setHoveredDpProfileEndpoint(null);
      setIsHoveringDpProfileLine(false);
      return;
    }

    // Profile click capture
    if (event.type === "pointerup" && profileActive && dpClickStartRef.current) {
      const dx = event.clientX - dpClickStartRef.current.x;
      const dy = event.clientY - dpClickStartRef.current.y;
      if (Math.sqrt(dx * dx + dy * dy) < 3) {
        const canvas = dpOverlayRef.current;
        if (canvas && displayedDpBytes) {
          const rect = canvas.getBoundingClientRect();
          const screenX = (event.clientX - rect.left) * (canvas.width / rect.width);
          const screenY = (event.clientY - rect.top) * (canvas.height / rect.height);
          const imgCol = (screenX - dpPanX) / dpZoom;
          const imgRow = (screenY - dpPanY) / dpZoom;
          if (imgCol >= 0 && imgCol < detCols && imgRow >= 0 && imgRow < detRows) {
            // profile points use the mask convention the sampler reads: a click on a pixel center is that pixel's index
            const point = {
              row: Math.max(0, Math.min(detRows - 1, canvasToMask(screenY, dpZoom, dpPanY))),
              col: Math.max(0, Math.min(detCols - 1, canvasToMask(screenX, dpZoom, dpPanX))),
            };
            if (profilePoints.length === 0 || profilePoints.length === 2) {
              setProfileLine([point]);
              setProfileData(null);
            } else {
              const p0 = profilePoints[0];
              setProfileLine([p0, point]);
            }
          }
        }
      }
    }
    dpClickStartRef.current = null;
    setIsDraggingDP(false); setIsDraggingResize(false); setIsDraggingResizeInner(false);
    setDraggingDpProfileEndpoint(null);
    setIsDraggingDpProfileLine(false);
    setHoveredDpProfileEndpoint(null);
    setIsHoveringDpProfileLine(false);
    dpProfileDragStartRef.current = null;
  };
  const handleDpMouseLeave = () => {
    // Capture can be lost when the canvas is replaced. The owner-filtered
    // window handlers continue the gesture outside it until real up/cancel.
    if (dpPointerOwner.active) return;
    dpClickStartRef.current = null;
    finishDpRoiInteraction();
    setIsDraggingDP(false); setIsDraggingResize(false); setIsDraggingResizeInner(false);
    setDraggingDpProfileEndpoint(null);
    setIsDraggingDpProfileLine(false);
    setHoveredDpProfileEndpoint(null);
    setIsHoveringDpProfileLine(false);
    dpProfileDragStartRef.current = null;
    setIsHoveringResize(false); setIsHoveringResizeInner(false);
    setCursorInfo(prev => prev?.panel === "DP" ? null : prev);
  };
  // Keep global delivery on the latest committed geometry/state, without
  // detaching listeners during drag rerenders or processing canvas events twice.
  const dpPointerHandlersRef = React.useRef({ move: handleDpMouseMove, up: handleDpMouseUp });
  React.useLayoutEffect(() => {
    dpPointerHandlersRef.current = { move: handleDpMouseMove, up: handleDpMouseUp };
  });
  React.useEffect(() => {
    const onMove = (event: PointerEvent) => {
      if (!dpPointerOwner.owns(event) || event.target === dpOverlayRef.current) return;
      dpPointerHandlersRef.current.move(event);
      event.preventDefault();
    };
    const onUp = (event: PointerEvent) => {
      if (dpPointerOwner.owns(event)) dpPointerHandlersRef.current.up(event);
    };
    window.addEventListener("pointermove", onMove, { passive: false });
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      dpPointerOwner.reset();
    };
  }, [dpPointerOwner]);

  // Set a panel's zoom/pan in its live view ref (read by wheel and touch gestures) and in React state.
  const setPanelView = (
    viewRef: React.RefObject<{ zoom: number; panX: number; panY: number; raf: number }>,
    setZoom: React.Dispatch<React.SetStateAction<number>>,
    setPanX: React.Dispatch<React.SetStateAction<number>>,
    setPanY: React.Dispatch<React.SetStateAction<number>>,
    zoom: number,
    panX: number,
    panY: number,
  ) => {
    const view = viewRef.current;
    view.zoom = zoom;
    view.panX = panX;
    view.panY = panY;
    setZoom(zoom);
    setPanX(panX);
    setPanY(panY);
  };

  const handleDpDoubleClick = () => setPanelView(dpViewRef, setDpZoom, setDpPanX, setDpPanY, 1, 0, 0);

  const handleViMouseDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (panelPan.vi.active) return;
    if (isPanelPan(event, viPanTool)) {
      if (!isDraggingVI && !isDraggingViRoi && !isDraggingViRoiResize
          && draggingViProfileEndpoint === null && !isDraggingViProfileLine) beginPanelPan("vi", event);
      return;
    }
    // Capture the pointer so a touch/mouse probe-drag keeps receiving move/up
    // events even when the finger leaves the small canvas. Needed for mobile
    // parity: touchscreens deliver these as pointer events (mirrors DP #751).
    event.currentTarget.setPointerCapture(event.pointerId);
    const canvas = virtualOverlayRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const screenX = (event.clientX - rect.left) * (canvas.width / rect.width);
    const screenY = (event.clientY - rect.top) * (canvas.height / rect.height);
    // scan_indices and pos_row/pos_col center scan pixel i at i (the image draws it over [i, i + 1))
    const maskRow = canvasToMask(screenY, viZoom, viPanY);
    const maskCol = canvasToMask(screenX, viZoom, viPanX);

    // VI Profile mode - click to set points
    if (viProfileActive) {
      viClickStartRef.current = { x: screenX, y: screenY };
      if (viProfilePoints.length === 2) {
        const p0 = viProfilePoints[0];
        const p1 = viProfilePoints[1];
        const hitRadius = 10 / viZoom;
        const d0 = Math.sqrt((maskCol - p0.col) ** 2 + (maskRow - p0.row) ** 2);
        const d1 = Math.sqrt((maskCol - p1.col) ** 2 + (maskRow - p1.row) ** 2);
        if (d0 <= hitRadius || d1 <= hitRadius) {
          setDraggingViProfileEndpoint(d0 <= d1 ? 0 : 1);
          setIsDraggingVI(false);
          return;
        }
        if (pointToSegmentDistance(maskCol, maskRow, p0.col, p0.row, p1.col, p1.row) <= hitRadius) {
          setIsDraggingViProfileLine(true);
          viProfileDragStartRef.current = {
            row: maskRow,
            col: maskCol,
            p0: { row: p0.row, col: p0.col },
            p1: { row: p1.row, col: p1.col },
          };
          setIsDraggingVI(false);
          return;
        }
      }
      return;
    }

    // Scan ROI active: resize from its edge, move from inside, otherwise teleport.
    // A resize remembers the press so the edge follows the pointer from where it was grabbed.
    if (viRoiMode && viRoiMode !== "off") {
      const grab = grabViRoi(maskRow, maskCol);
      if (grab.action === "resize") {
        viResizeStartRef.current = {
          pointerRow: maskRow,
          pointerCol: maskCol,
          radius: viRoiRadius || 5,
          radiusInner: 0,
          width: viRoiWidth || 10,
          height: viRoiHeight || 10,
          rows: grab.rows,
          cols: grab.cols,
        };
        setIsDraggingViRoiResize(true);
        return;
      }
      setIsDraggingViRoi(true);
      if (grab.action === "move") {
        viRoiDragOffsetRef.current = { dRow: maskRow - localViRoiCenterRow, dCol: maskCol - localViRoiCenterCol };
      } else {
        viRoiDragOffsetRef.current = { dRow: 0, dCol: 0 };
        setLocalViRoiCenterRow(maskRow);
        setLocalViRoiCenterCol(maskCol);
        requestScanRegion(
          Math.round(Math.max(0, Math.min(shapeRows - 1, maskRow))),
          Math.round(Math.max(0, Math.min(shapeCols - 1, maskCol))),
        );
      }
      return;
    }

    // Regular position selection (when ROI is off)
    setIsDraggingVI(true);
    // Snap to the scan pixel under the pointer so the crosshair marks the exact
    // pixel the CBED is sampled from (not the fractional cursor position).
    const scanRow = Math.round(Math.max(0, Math.min(shapeRows - 1, maskRow)));
    const scanCol = Math.round(Math.max(0, Math.min(shapeCols - 1, maskCol)));
    updateScanPosition(scanRow, scanCol);
  };

  const handleViMouseMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (movePanelPan("vi", event)) return;
    const canvas = virtualOverlayRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const screenX = (event.clientX - rect.left) * (canvas.width / rect.width);
    const screenY = (event.clientY - rect.top) * (canvas.height / rect.height);
    const imageRow = (screenY - viPanY) / viZoom;
    const imageCol = (screenX - viPanX) / viZoom;
    const maskRow = canvasToMask(screenY, viZoom, viPanY);
    const maskCol = canvasToMask(screenX, viZoom, viPanX);

    // Fast path: skip cursor readout during any active drag, which avoids setCursorInfo re-renders
    const anyViDrag = isDraggingVI || isDraggingViRoi || isDraggingViRoiResize
      || draggingViProfileEndpoint !== null || isDraggingViProfileLine;

    // Cursor readout: look up raw VI value at pixel position
    if (!anyViDrag) {
      const pxRow = Math.floor(imageRow);
      const pxCol = Math.floor(imageCol);
      if (pxRow >= 0 && pxRow < shapeRows && pxCol >= 0 && pxCol < shapeCols && rawVirtualImageRef.current) {
        const raw = rawVirtualImageRef.current;
        setCursorInfo({ row: pxRow, col: pxCol, value: raw[pxRow * shapeCols + pxCol], panel: "VI" });
      } else {
        setCursorInfo(prev => prev?.panel === "VI" ? null : prev);
      }
    }

    if (viProfileActive && viProfilePoints.length === 2) {
      const p0 = viProfilePoints[0];
      const p1 = viProfilePoints[1];
      const hitRadius = 10 / viZoom;
      const d0 = Math.sqrt((maskCol - p0.col) ** 2 + (maskRow - p0.row) ** 2);
      const d1 = Math.sqrt((maskCol - p1.col) ** 2 + (maskRow - p1.row) ** 2);
      if (draggingViProfileEndpoint !== null) {
        const clampedRow = Math.max(0, Math.min(shapeRows - 1, maskRow));
        const clampedCol = Math.max(0, Math.min(shapeCols - 1, maskCol));
        const next = [
          draggingViProfileEndpoint === 0 ? { row: clampedRow, col: clampedCol } : viProfilePoints[0],
          draggingViProfileEndpoint === 1 ? { row: clampedRow, col: clampedCol } : viProfilePoints[1],
        ];
        setViProfilePoints(next);
        return;
      }
      if (isDraggingViProfileLine && viProfileDragStartRef.current) {
        const next = dragProfileLine(viProfileDragStartRef.current, maskRow, maskCol, shapeRows, shapeCols);
        setViProfilePoints(next);
        return;
      }
      const nextHoveredEndpoint: 0 | 1 | null = d0 <= hitRadius ? 0 : d1 <= hitRadius ? 1 : null;
      const nextHoverLine = nextHoveredEndpoint === null && pointToSegmentDistance(maskCol, maskRow, p0.col, p0.row, p1.col, p1.row) <= hitRadius;
      setHoveredViProfileEndpoint(nextHoveredEndpoint);
      setIsHoveringViProfileLine(nextHoverLine);
      return;
    } else {
      if (hoveredViProfileEndpoint !== null) setHoveredViProfileEndpoint(null);
      if (isHoveringViProfileLine) setIsHoveringViProfileLine(false);
    }

    // Scan ROI resize: the edge follows the pointer from the press (resizeDetectorFromPointer), in whole scan pixels
    if (isDraggingViRoiResize && viResizeStartRef.current) {
      const geometry = resizeDetectorFromPointer({
        mode: viRoiMode as DetectorRoiMode,
        centerRow: localViRoiCenterRow,
        centerCol: localViRoiCenterCol,
        pointerRow: maskRow,
        pointerCol: maskCol,
        start: viResizeStartRef.current,
        preserveAspect: event.shiftKey,
      });
      if (geometry?.width !== undefined && geometry.height !== undefined
          && Number.isFinite(geometry.width) && Number.isFinite(geometry.height)) {
        setViRoiWidth(Math.max(2, Math.round(geometry.width)));
        setViRoiHeight(Math.max(2, Math.round(geometry.height)));
      } else if (geometry?.radius !== undefined && Number.isFinite(geometry.radius)) {
        setViRoiRadius(Math.max(1, Math.round(geometry.radius)));
      }
      return;
    }

    // Check hover state for resize handles (same as DP)
    if (!isDraggingViRoi) {
      setIsHoveringViRoiResize(grabViRoi(maskRow, maskCol).action === "resize");
      if (viRoiMode && viRoiMode !== "off") return;  // Don't update position when ROI active
    }

    // VI ROI center drag keeps the press offset, as the DP ROI drag does
    if (isDraggingViRoi) {
      const centerRow = maskRow - viRoiDragOffsetRef.current.dRow;
      const centerCol = maskCol - viRoiDragOffsetRef.current.dCol;
      if (!Number.isFinite(centerRow) || !Number.isFinite(centerCol)) return;
      setLocalViRoiCenterRow(centerRow);
      setLocalViRoiCenterCol(centerCol);
      // Compound trait update: a single observer fires Python-side, so the reduced DP is
      // never computed against split-trait state (old col + new row, or vice versa).
      requestScanRegion(
        Math.round(Math.max(0, Math.min(shapeRows - 1, centerRow))),
        Math.round(Math.max(0, Math.min(shapeCols - 1, centerCol))),
      );
      return;
    }

    // Handle regular position dragging (when ROI is off)
    if (!isDraggingVI) return;
    // Snap to the scan pixel under the pointer so the crosshair tracks discrete
    // sampled positions, matching the CBED actually shown.
    const scanRow = Math.round(Math.max(0, Math.min(shapeRows - 1, maskRow)));
    const scanCol = Math.round(Math.max(0, Math.min(shapeCols - 1, maskCol)));
    updateScanPosition(scanRow, scanCol);
  };

  const handleViMouseUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (panelPan.vi.active) { panelPan.vi.release(event); return; }
    flushScanPosition();
    flushScanRegion();
    if (draggingViProfileEndpoint !== null || isDraggingViProfileLine) {
      setDraggingViProfileEndpoint(null);
      setIsDraggingViProfileLine(false);
      viProfileDragStartRef.current = null;
      viClickStartRef.current = null;
      setIsDraggingVI(false);
      setIsDraggingViRoi(false);
      setIsDraggingViRoiResize(false);
      setHoveredViProfileEndpoint(null);
      setIsHoveringViProfileLine(false);
      return;
    }

    // VI Profile mode - complete point selection
    if (viProfileActive && viClickStartRef.current) {
      const canvas = virtualOverlayRef.current;
      if (canvas) {
        const rect = canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const endX = (event.clientX - rect.left) * (canvas.width / rect.width);
          const endY = (event.clientY - rect.top) * (canvas.height / rect.height);
          const dx = endX - viClickStartRef.current.x;
          const dy = endY - viClickStartRef.current.y;
          const wasDrag = Math.sqrt(dx * dx + dy * dy) > 3;

          if (!wasDrag) {
            // Click to add a point on the scan pixel under the pointer (pixel i centered at i, as the sampler reads it)
            const point = {
              row: Math.round(Math.max(0, Math.min(shapeRows - 1, canvasToMask(endY, viZoom, viPanY)))),
              col: Math.round(Math.max(0, Math.min(shapeCols - 1, canvasToMask(endX, viZoom, viPanX)))),
            };
            if (viProfilePoints.length < 2) {
              setViProfilePoints([...viProfilePoints, point]);
            } else {
              setViProfilePoints([point]);
            }
          }
        }
      }
      viClickStartRef.current = null;
    }

    setDraggingViProfileEndpoint(null);
    setIsDraggingViProfileLine(false);
    setHoveredViProfileEndpoint(null);
    setIsHoveringViProfileLine(false);
    viProfileDragStartRef.current = null;
    setIsDraggingVI(false);
    setIsDraggingViRoi(false);
    setIsDraggingViRoiResize(false);
  };
  const handleViMouseLeave = () => {
    flushScanPosition();
    flushScanRegion();
    viClickStartRef.current = null;
    setDraggingViProfileEndpoint(null);
    setIsDraggingViProfileLine(false);
    setHoveredViProfileEndpoint(null);
    setIsHoveringViProfileLine(false);
    viProfileDragStartRef.current = null;
    setIsDraggingVI(false);
    setIsDraggingViRoi(false);
    setIsDraggingViRoiResize(false);
    setIsHoveringViRoiResize(false);
    setCursorInfo(prev => prev?.panel === "VI" ? null : prev);
  };
  const handleViDoubleClick = () => setPanelView(viViewRef, setViZoom, setViPanX, setViPanY, 1, 0, 0);
  const handleFftDoubleClick = () => {
    setPanelView(fftViewRef, setFftZoom, setFftPanX, setFftPanY, 1, 0, 0);
    setFftClickInfo(null);
  };

  const canvasPointFromClient = (
    canvas: HTMLCanvasElement,
    clientX: number,
    clientY: number,
  ): { x: number; y: number } => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    return {
      x: (clientX - rect.left) * (canvas.width / rect.width),
      y: (clientY - rect.top) * (canvas.height / rect.height),
    };
  };

  const getTouchPanelRefs = (kind: TouchPanelKind) => {
    if (kind === "dp") {
      return {
        canvasRef: dpOverlayRef,
        viewRef: dpViewRef,
        setZoom: setDpZoom,
        setPanX: setDpPanX,
        setPanY: setDpPanY,
        reset: handleDpDoubleClick,
      };
    }
    if (kind === "vi") {
      return {
        canvasRef: virtualOverlayRef,
        viewRef: viViewRef,
        setZoom: setViZoom,
        setPanX: setViPanX,
        setPanY: setViPanY,
        reset: handleViDoubleClick,
      };
    }
    return {
      canvasRef: fftOverlayRef,
      viewRef: fftViewRef,
      setZoom: setFftZoom,
      setPanX: setFftPanX,
      setPanY: setFftPanY,
      reset: handleFftDoubleClick,
    };
  };

  const handlePanelTouchStart = (kind: TouchPanelKind) => (event: React.TouchEvent<HTMLCanvasElement>) => {
    const refs = getTouchPanelRefs(kind);
    const canvas = refs.canvasRef.current;
    if (!canvas) return;

    if (event.touches.length === 1) {
      const now = window.performance.now();
      const previousTap = lastTapRef.current;
      lastTapRef.current = { kind, time: now };
      if (previousTap && previousTap.kind === kind && now - previousTap.time < 320) {
        event.preventDefault();
        refs.reset();
        touchTransformRef.current = null;
        return;
      }

      if (kind !== "fft" && refs.viewRef.current.zoom <= 1) {
        touchTransformRef.current = null;
        return;
      }

      const touch = event.touches[0];
      touchTransformRef.current = {
        kind,
        mode: "pan",
        startX: touch.clientX,
        startY: touch.clientY,
        startDistance: 0,
        startMidX: touch.clientX,
        startMidY: touch.clientY,
        startZoom: refs.viewRef.current.zoom,
        startPanX: refs.viewRef.current.panX,
        startPanY: refs.viewRef.current.panY,
      };
      event.preventDefault();
      return;
    }

    if (event.touches.length >= 2) {
      const first = event.touches[0];
      const second = event.touches[1];
      const midpoint = touchMidpoint(first, second);
      touchTransformRef.current = {
        kind,
        mode: "pinch",
        startX: midpoint.x,
        startY: midpoint.y,
        startDistance: touchDistance(first, second),
        startMidX: midpoint.x,
        startMidY: midpoint.y,
        startZoom: refs.viewRef.current.zoom,
        startPanX: refs.viewRef.current.panX,
        startPanY: refs.viewRef.current.panY,
      };
      event.preventDefault();
    }
  };

  const handlePanelTouchMove = (kind: TouchPanelKind) => (event: React.TouchEvent<HTMLCanvasElement>) => {
    const state = touchTransformRef.current;
    if (!state || state.kind !== kind) return;
    const refs = getTouchPanelRefs(kind);
    const canvas = refs.canvasRef.current;
    if (!canvas) return;

    if (state.mode === "pan" && event.touches.length === 1) {
      const touch = event.touches[0];
      const rect = canvas.getBoundingClientRect();
      const dx = (touch.clientX - state.startX) * (canvas.width / rect.width);
      const dy = (touch.clientY - state.startY) * (canvas.height / rect.height);
      setPanelView(
        refs.viewRef,
        refs.setZoom,
        refs.setPanX,
        refs.setPanY,
        state.startZoom,
        state.startPanX + dx,
        state.startPanY + dy,
      );
      event.preventDefault();
      return;
    }

    if (state.mode === "pinch" && event.touches.length >= 2) {
      const first = event.touches[0];
      const second = event.touches[1];
      const midpoint = touchMidpoint(first, second);
      const startCanvasPoint = canvasPointFromClient(canvas, state.startMidX, state.startMidY);
      const currentCanvasPoint = canvasPointFromClient(canvas, midpoint.x, midpoint.y);
      const ratio = state.startDistance > 0 ? touchDistance(first, second) / state.startDistance : 1;
      const newZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, state.startZoom * ratio));
      const imageX = (startCanvasPoint.x - state.startPanX) / state.startZoom;
      const imageY = (startCanvasPoint.y - state.startPanY) / state.startZoom;
      setPanelView(
        refs.viewRef,
        refs.setZoom,
        refs.setPanX,
        refs.setPanY,
        newZoom,
        currentCanvasPoint.x - imageX * newZoom,
        currentCanvasPoint.y - imageY * newZoom,
      );
      event.preventDefault();
    }
  };

  const handlePanelTouchEnd = (event: React.TouchEvent<HTMLCanvasElement>) => {
    if (event.touches.length === 0) {
      touchTransformRef.current = null;
    }
  };

  // FFT drag-to-pan handlers
  const handleFftMouseDown = (event: React.MouseEvent<HTMLCanvasElement>) => {
    fftClickStartRef.current = { x: event.clientX, y: event.clientY };
    setIsDraggingFFT(true);
    setFftDragStart({ x: event.clientX, y: event.clientY, panX: fftPanX, panY: fftPanY });
  };

  const handleFftMouseMove = (event: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDraggingFFT || !fftDragStart) return;
    const canvas = fftOverlayRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const dx = (event.clientX - fftDragStart.x) * scaleX;
    const dy = (event.clientY - fftDragStart.y) * scaleY;
    setFftPanX(fftDragStart.panX + dx);
    setFftPanY(fftDragStart.panY + dy);
  };

  const handleFftMouseUp = async (event: React.MouseEvent<HTMLCanvasElement>) => {
    // End the drag before the asynchronous peak refine: a refine that fails
    // must not leave the panel panning with no button held.
    const clickStart = fftClickStartRef.current;
    fftClickStartRef.current = null;
    setIsDraggingFFT(false);
    setFftDragStart(null);
    // A press that moved less than 3 px is a click that measures a d-spacing.
    if (!clickStart || Math.hypot(event.clientX - clickStart.x, event.clientY - clickStart.y) >= 3) return;
    const canvas = fftOverlayRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const canvasX = (event.clientX - rect.left) * scaleX;
    const canvasY = (event.clientY - rect.top) * scaleY;
    const spectrum = fftSpectrumRef.current;
    if (!spectrum) return;
    const { width: fftW, height: fftH } = spectrum;
    // Reverse the render transform: canvas coords -> image coords.
    // Render: translate(panX, panY); scale(zoom); drawImage(offscreen, 0,0,fftW,fftH, 0,0,canvasW,canvasH)
    // So: canvasX = panX + zoom * (imgCol * canvasW / fftW)  →  imgCol = (canvasX - panX) / zoom * fftW / canvasW
    let imgCol = ((canvasX - fftPanX) / fftZoom) * (fftW / canvas.width);
    let imgRow = ((canvasY - fftPanY) / fftZoom) * (fftH / canvas.height);
    if (imgCol < 0 || imgCol >= fftW || imgRow < 0 || imgRow >= fftH) return;
    let magForSnap = fftMagCacheRef.current;
    if (!magForSnap && fftGpuActiveRef.current && fftGpuEngineRef.current) {
      try {
        const magRes = await fftGpuEngineRef.current.readMagnitudeAsync();
        if (fftSpectrumRef.current !== spectrum) return;
        if (magRes && magRes.width === fftW && magRes.height === fftH) {
          magForSnap = magRes.data;
          fftMagCacheRef.current = magForSnap;
        }
      } catch (error) {
        console.error("[Show4DSTEM] WebGPU FFT magnitude readback failed", error);
        return;
      }
    }
    // Snap to nearest peak in FFT magnitude, excluding the central DC spike
    if (magForSnap) {
      let snapped: { row: number; col: number };
      try {
        snapped = await resolveFftClickSnap(
          magForSnap,
          fftW,
          fftH,
          imgRow,
          imgCol,
          FFT_SNAP_RADIUS,
          findFFTPeakBrowser,
          1.5,
        );
      } catch (error) {
        console.error("[Show4DSTEM] WebGPU FFT peak refinement failed", error);
        return;
      }
      imgCol = snapped.col;
      imgRow = snapped.row;
    }
    if (fftSpectrumRef.current !== spectrum) return;
    const readout = fftClickReadout(imgRow, imgCol, fftH, fftW, spectrum.pixelSize);  // null on the DC center
    setFftClickInfo(readout && { row: imgRow, col: imgCol, ...readout });
  };
  const handleFftMouseLeave = () => { fftClickStartRef.current = null; setIsDraggingFFT(false); setFftDragStart(null); };

  // ── Canvas resize handlers ──
  const handleCanvasResizeStart = (event: React.PointerEvent, panel: "dp" | "vi") => {
    event.stopPropagation();
    event.preventDefault();
    // Use the same bounds as the fitted panels in a compact row. The desktop
    // minimum can be wider than the panel already under the pointer.
    const compact = sideBySideLimit < MIN_CANVAS_SIZE;
    const minSize = compact ? SIDE_BY_SIDE_MIN : MIN_CANVAS_SIZE;
    let maxSize = Infinity;
    if (compact) {
      if (syncResize || panel === "dp") maxSize = sideBySideLimit;
      else if (liveStream) maxSize = sharedImageRoom;
    }
    setIsResizingCanvas(true);
    setResizeCanvasStart({ x: event.clientX, y: event.clientY, size: panel === "dp" ? canvasSize : viCanvasSize,
      minSize, maxSize, panel });
  };

  React.useEffect(() => {
    if (!isResizingCanvas) return;
    let rafId = 0;
    let latestSize = resizeCanvasStart ? resizeCanvasStart.size : canvasSize;
    const updateSize = (size: number) => {
      if (syncResize || resizeCanvasStart?.panel === "dp") setCanvasSize(size);
      if (syncResize || resizeCanvasStart?.panel === "vi") setViCanvasSize(size);
    };
    const handleMouseMove = (event: MouseEvent) => {
      if (!resizeCanvasStart) return;
      const delta = Math.max(event.clientX - resizeCanvasStart.x, event.clientY - resizeCanvasStart.y);
      latestSize = Math.min(resizeCanvasStart.maxSize, Math.max(resizeCanvasStart.minSize, resizeCanvasStart.size + delta));
      if (!rafId) {
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          updateSize(latestSize);
        });
      }
    };
    const handleMouseUp = () => {
      cancelAnimationFrame(rafId);
      updateSize(latestSize);
      if (syncResize || resizeCanvasStart?.panel === "dp") setDpPanelWidthPx(Math.round(latestSize));
      if (syncResize || resizeCanvasStart?.panel === "vi") setViPanelWidthPx(Math.round(latestSize));
      setIsResizingCanvas(false);
      setResizeCanvasStart(null);
    };
    document.addEventListener("pointermove", handleMouseMove);
    document.addEventListener("pointerup", handleMouseUp);
    document.addEventListener("pointercancel", handleMouseUp);
    return () => {
      cancelAnimationFrame(rafId);
      document.removeEventListener("pointermove", handleMouseMove);
      document.removeEventListener("pointerup", handleMouseUp);
      document.removeEventListener("pointercancel", handleMouseUp);
    };
  }, [isResizingCanvas, resizeCanvasStart, syncResize, setDpPanelWidthPx, setViPanelWidthPx]);

  const handleCompareGridResizeStart = React.useCallback((event: React.PointerEvent<HTMLElement>, panelScale = 1) => {
    event.stopPropagation();
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    compareGridResizeCleanupRef.current?.();
    const startX = event.clientX;
    const startY = event.clientY;
    const startWidth = compareGridWidth;
    const resizeScale = Math.max(1, Number.isFinite(panelScale) ? panelScale : 1);
    let rafId = 0;
    let latestWidth = startWidth;
    const handlePointerMove = (event: PointerEvent) => {
      const delta = Math.max(event.clientX - startX, event.clientY - startY);
      latestWidth = Math.max(MIN_COMPARE_GRID_WIDTH, startWidth + delta * resizeScale);
      if (!rafId) {
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          setCompareGridPreviewWidth(latestWidth);
        });
      }
      event.preventDefault();
    };
    const handlePointerUp = () => {
      cancelAnimationFrame(rafId);
      setCompareGridWidthPx(Math.round(latestWidth));
      setCompareGridPreviewWidth(null);
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerup", handlePointerUp);
      window.removeEventListener("pointercancel", handlePointerUp);
      compareGridResizeCleanupRef.current = null;
    };
    compareGridResizeCleanupRef.current = handlePointerUp;
    window.addEventListener("pointermove", handlePointerMove, { passive: false });
    window.addEventListener("pointerup", handlePointerUp);
    window.addEventListener("pointercancel", handlePointerUp);
  }, [compareGridWidth, setCompareGridWidthPx]);

  const compareScanRegion = React.useMemo(() => ({
    mode: viRoiMode, row: localViRoiCenterRow, col: localViRoiCenterCol,
    radius: viRoiRadius || 5, width: viRoiWidth || 10, height: viRoiHeight || 10,
  }), [viRoiMode, localViRoiCenterRow, localViRoiCenterCol, viRoiRadius, viRoiWidth, viRoiHeight]);
  const handleComparePositionChange = React.useCallback((row: number, col: number, commit = false) => {
    if (!Number.isFinite(row) || !Number.isFinite(col)) return;
    if (viRoiMode === "off") {
      updateScanPosition(row, col, commit);
      return;
    }
    setLocalViRoiCenterRow(row);
    setLocalViRoiCenterCol(col);
    requestScanRegion(row, col);
    if (commit) flushScanRegion();
  }, [viRoiMode, updateScanPosition, requestScanRegion, flushScanRegion]);

  const selectCompareFrame = React.useCallback((idx: number) => {
    setFrameIdx(Math.max(0, Math.min(nFrames - 1, idx)));
  }, [nFrames, setFrameIdx]);
  const setCompareGpuRenderer = React.useCallback((renderNow: (() => void) | null) => {
    compareGpuRenderNowRef.current = renderNow;
  }, []);

  React.useEffect(() => {
    return () => {
      compareGridResizeCleanupRef.current?.();
    };
  }, []);

  // ─────────────────────────────────────────────────────────────────────────
  // Render
  // ─────────────────────────────────────────────────────────────────────────

  // Theme-aware select style
  const themedSelect = React.useMemo(() => ({
    ...controlPanel.select,
    bgcolor: themeColors.controlBg,
    color: themeColors.text,
    "& .MuiSelect-select": { py: 0.5 },
    "& .MuiOutlinedInput-notchedOutline": { borderColor: themeColors.border },
    "&:hover .MuiOutlinedInput-notchedOutline": { borderColor: themeColors.accent },
  }), [themeColors]);

  const themedMenuProps = React.useMemo(() => ({
    ...upwardMenuProps,
    slotProps: { paper: { sx: { bgcolor: themeColors.controlBg, color: themeColors.text, border: `1px solid ${themeColors.border}` } } },
  }), [themeColors]);
  const statsBarSx = {
    mt: `${SPACING.XS}px`,
    px: 1,
    py: 0.5,
    minHeight: 28,
    bgcolor: themeColors.bgAlt,
    display: "flex",
    columnGap: 1.25,
    alignItems: "center",
    // Source buttons that do not fit beside the stats wrap to a second row
    // rather than being clipped (DPC row, DPC col, iDPC on a narrow panel).
    flexWrap: "wrap",
    maxWidth: "100%",
    overflow: "hidden",
    boxSizing: "border-box",
    "@media (max-width: 700px)": {
      mt: 0,
      px: 0.5,
      py: 0.25,
      minHeight: 24,
      columnGap: "6px",
    },
  };
  const statsTextSx = {
    fontSize: 11,
    lineHeight: 1.4,
    color: themeColors.textMuted,
    whiteSpace: "nowrap",
    flexShrink: 0,
  };
  // While a scan streams the statistics change with every row. Remove the row until the image settles.
  const showSettledStats = showStats && !streaming;
  const viSourceButtonSx = (source: string, active = false) => {
    const color = viSourceDisplayColor(source, themeInfo.theme);
    return {
      ...statsTextSx,
      color,
      fontWeight: active ? 800 : 700,
      opacity: active ? 1 : 0.9,
      background: "none",
      border: 0,
      padding: 0,
      cursor: "pointer",
      display: "inline-flex",
      alignItems: "center",
      whiteSpace: "nowrap",
      position: "relative",
      // Split the space between adjacent labels into two contiguous hover targets.
      "&::after": { content: '""', position: "absolute", insetBlock: 0, insetInline: "calc(var(--source-gap) / -2)" },
      "&:hover": { color, opacity: 1, textDecoration: "underline" },
    };
  };
  const statsValueSx = { color: themeColors.accent };

  /** The Range menu above a histogram: the full range, or the data between two percentiles. */
  const contrastRangeMenu = (what: "Image" | "Pattern", choice: string, choose: (choice: string) => void) => (
    <Select
      value={choice}
      onChange={(event) => choose(String(event.target.value))}
      size="small"
      title="Contrast range: all of the data, or the data between two percentiles. The two handles on the histogram set any other range."
      inputProps={{ "aria-label": `${what} contrast range` }}
      sx={{ ...themedSelect, minWidth: 0, width: 96, fontSize: 10 }}
      MenuProps={themedMenuProps}
    >
      <MenuItem value="full">Full range</MenuItem>
      {CONTRAST_PERCENTILES.map(pair => (
        <MenuItem key={pair.join(",")} value={pair.join(",")}>{percentilesLabel(pair)}</MenuItem>
      ))}
      {percentilesOfChoice(choice) && !CONTRAST_PERCENTILES.some(pair => pair.join(",") === choice)
        && <MenuItem value={choice}>{percentilesLabel(percentilesOfChoice(choice)!)}</MenuItem>}
      {choice === "handles" && <MenuItem value="handles">Handles</MenuItem>}
    </Select>
  );

  const keyboardShortcutItems = React.useMemo((): [string, string][] => [
    ["↑ / ↓", "Move scan row"],
    ["← / →", "Move scan col"],
    ["Shift+Arrows", "Move ×10"],
    ...(nFrames > 1 ? [["[ / ]", `Prev / next ${frameDimLabel.toLowerCase()}`] as [string, string]] : []),
    ...(nFrames > 1 && !compareMode ? [["Space", "Play / pause"] as [string, string]] : []),
    ["R", "Reset all zoom/pan"],
    ["Esc", "Release keyboard focus"],
    ["Scroll", "Zoom"],
    ["Dbl-click", "Reset view"],
  ], [compareMode, frameDimLabel, nFrames]);
  const squarePanelWidth = `min(${canvasSize}px, 100%)`;
  const viPanelWidth = compareMode ? `min(${compareGridWidth}px, 100%)` : `min(${viCanvasWidth}px, 100%)`;
  const mobileTightLayout = nFrames > 1;
  const mobilePanelSx = {
    "@media (max-width: 700px)": {
      width: "100%",
      maxWidth: "100%",
      minWidth: 0,
    },
  };
  const mobileImageBoxSx = {
    "@media (max-width: 700px)": {
      maxWidth: "100%",
    },
  };
  const panelHeaderSx = {
    mb: `${SPACING.XS}px`,
    minHeight: 28,
    height: "auto",
    minWidth: 0,
    maxWidth: "100%",
    flexWrap: "wrap",
    gap: `${SPACING.XS}px`,
    "@media (max-width: 700px)": {
      mb: mobileTightLayout ? 0 : "1px",
      minHeight: mobileTightLayout ? 18 : 22,
      rowGap: "1px",
    },
  };
  const hideBetweenPanelsOnMobileSx = mobileTightLayout
    ? { "@media (max-width: 700px)": { display: "none" } }
    : {};
  const optionLabel = (value: string | undefined | null): string => {
    if (!value) return "";
    return value.charAt(0).toUpperCase() + value.slice(1);
  };
  const mobileOptionToggleSx = {
    ...compactButton,
    display: "none",
    mt: `${SPACING.XS}px`,
    width: "100%",
    justifyContent: "space-between",
    border: `1px solid ${themeColors.border}`,
    bgcolor: themeColors.controlBg,
    color: themeColors.text,
    textTransform: "none",
    "@media (max-width: 700px)": {
      display: "flex",
      mt: "2px",
      minHeight: 22,
      px: 0.5,
      py: 0,
      fontSize: 10,
      lineHeight: "18px",
      "& .MuiButton-endIcon": { ml: 0.25, mr: 0 },
      "& .MuiSvgIcon-root": { fontSize: 16 },
    },
  };
  const mobileOptionSummarySx = {
    ml: 1,
    color: themeColors.textMuted,
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
    minWidth: 0,
    flex: 1,
    textAlign: "right",
  };
  const mobileOptionsPanelSx = (open: boolean) => ({
    mt: `${SPACING.XS}px`,
    display: "grid",
    gridTemplateRows: "1fr",
    opacity: 1,
    transition: "grid-template-rows 180ms ease, opacity 160ms ease",
    "@media (max-width: 700px)": {
      mt: open ? "2px" : 0,
      gridTemplateRows: open ? "1fr" : "0fr",
      opacity: open ? 1 : 0,
      pointerEvents: open ? "auto" : "none",
    },
  });
  // The Range menu and its histogram sit side by side, beside the panel's other controls.
  const histogramBesideSx = {
    display: "flex", flexDirection: "row", alignItems: "center", gap: `${SPACING.XS}px`, flex: "0 0 auto", maxWidth: "100%",
  } as const;
  const mobileOptionsContentSx = {
    minHeight: 0,
    overflow: "hidden",
    display: "flex",
    gap: `${SPACING.XS}px`,
    alignItems: "center",
    width: "100%",
    maxWidth: "100%",
    boxSizing: "border-box",
    flexWrap: "wrap",
  };
  const apertureSummary = !roiVirtualDetectorActive ? "" : (
    roiMode === "annular" ? `Annular ${Math.round(roiRadiusInner)}–${Math.round(roiRadius)}px`
    : roiMode === "rect" ? `Rect ${Math.round(roiWidth)}×${Math.round(roiHeight)}px`
    : roiMode === "circle" || roiMode === "square" ? `${optionLabel(roiMode)} ${Math.round(roiRadius)}px`
    : optionLabel(roiMode)
  );
  const dpOptionSummary = [apertureSummary, optionLabel(dpColormap), dpScaleMode === "log" ? "Log" : "Lin"]
    .filter(Boolean).join(" | ");
  const scanRoiSummary = viRoiMode === "off" ? "" : viRoiMode === "rect"
    ? `Scan ROI ${Math.round(viRoiWidth)}×${Math.round(viRoiHeight)}px`
    : `Scan ROI ${optionLabel(viRoiMode)} ${Math.round(viRoiRadius || 5)}px`;
  const viOptionSummary = [viSourceLabel(activeViSource), scanRoiSummary, optionLabel(viColormap),
    viScaleMode === "log" ? "Log" : "Lin"].filter(Boolean).join(" | ");
  const fftOptionSummary = `${fftScaleMode === "log" ? "Log" : "Lin"} | ${optionLabel(fftColormap)}${fftAuto ? " | Auto" : ""}`;
  const directBfCountText = Number(directBrightFieldPixels || 0) > 0
    ? `${Math.max(0, Math.round(Number(directBrightFieldPixels || 0)))} BF px`
    : "BF count appears after first run";
  const hasDirectCalibrationDownload = String(directCalibrationJson || "").trim().length > 0;
  const directProgressText = String(directStatus || "").trim()
    || (directBusy ? "Running direct ptycho..." : "");
  const directStatusIsFailure = directProgressText.startsWith("Direct ptycho failed");
  const hasDirectProductMap = viProductSourceOptions.includes("Direct");
  const showDirectCalibrationPanel = controlsVisible
    && directEnabled
    && hasDirectProductMap
    && hasDirectCalibrationDownload
    && !compareMode;
  const directC10Limit = Math.max(100, Math.ceil(Math.abs(Number(directC10Nm ?? 0)) * 2 / 25) * 25);
  const directC12Limit = Math.max(100, Math.ceil(Math.abs(Number(directC12Nm ?? 0)) * 2 / 25) * 25);
  const directTuneSliderSx = {
    ...sliderStyles.small,
    minWidth: 115,
    flex: 1,
    mx: 0.75,
  };
  const directCalSummary = `C10 ${Number(directC10Nm ?? 0).toFixed(0)} nm | C12 ${Number(directC12Nm ?? 0).toFixed(0)} nm | φ12 ${Number(directPhi12Deg ?? 0).toFixed(0)}° | rot ${Number(directRotationDeg ?? 0).toFixed(1)}°`;
  const directCalToggleSx = {
    ...compactButton,
    display: "flex",
    width: "100%",
    justifyContent: "space-between",
    border: `1px solid ${themeColors.border}`,
    bgcolor: themeColors.controlBg,
    color: themeColors.text,
    textTransform: "none",
    minHeight: 22,
    px: 0.75,
    py: 0,
    fontSize: 10,
    lineHeight: "20px",
    "& .MuiButton-endIcon": { ml: 0.25, mr: 0 },
    "& .MuiSvgIcon-root": { fontSize: 16 },
  };
  const directTuneCommit = React.useCallback((values?: {
    c10Nm?: number;
    c12Nm?: number;
    phi12Deg?: number;
    rotationDeg?: number;
  }) => {
    requestDirectManualReconstruct({
      c10Nm: Number(values?.c10Nm ?? directC10Nm ?? 0),
      c12Nm: Number(values?.c12Nm ?? directC12Nm ?? 0),
      phi12Deg: Number(values?.phi12Deg ?? directPhi12Deg ?? 0),
      rotationDeg: Number(values?.rotationDeg ?? directRotationDeg ?? 0),
    });
  }, [
    requestDirectManualReconstruct,
    directC10Nm,
    directC12Nm,
    directPhi12Deg,
    directRotationDeg,
  ]);
  const directTuneDebounceRef = React.useRef<number | null>(null);
  const scheduleDirectTuneCommit = React.useCallback((values?: {
    c10Nm?: number;
    c12Nm?: number;
    phi12Deg?: number;
    rotationDeg?: number;
  }) => {
    if (directBusy) return;
    if (directTuneDebounceRef.current !== null) {
      window.clearTimeout(directTuneDebounceRef.current);
    }
    directTuneDebounceRef.current = window.setTimeout(() => {
      directTuneDebounceRef.current = null;
      directTuneCommit(values);
    }, 350);
  }, [directBusy, directTuneCommit]);
  const commitDirectTuneNow = React.useCallback((values?: {
    c10Nm?: number;
    c12Nm?: number;
    phi12Deg?: number;
    rotationDeg?: number;
  }) => {
    if (directTuneDebounceRef.current !== null) {
      window.clearTimeout(directTuneDebounceRef.current);
      directTuneDebounceRef.current = null;
    }
    directTuneCommit(values);
  }, [directTuneCommit]);
  React.useEffect(() => () => {
    if (directTuneDebounceRef.current !== null) {
      window.clearTimeout(directTuneDebounceRef.current);
      directTuneDebounceRef.current = null;
    }
  }, []);
  const currentViSource = model.get("vi_source");
  const viGpuVisible = Boolean(
    !liveImage && !viDetail && viGpuRetainedReady
    && !compareMode
    && viGpuImageRef.current
    && (
      activeViSource === viGpuImageRef.current.source
      || currentViSource === viGpuImageRef.current.source
    ),
  );
  const getActiveViCanvas = React.useCallback(async (): Promise<HTMLCanvasElement | null> => {
    return viGpuVisible && virtualGpuCaptureRef.current
      ? virtualGpuCaptureRef.current() : virtualCanvasRef.current;
  }, [viGpuVisible]);
  const panelLoadingOverlaySx = React.useMemo(() => ({
    position: "absolute",
    inset: 0,
    zIndex: 8,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    bgcolor: themeInfo.theme === "dark" ? "rgba(15,18,22,0.88)" : "rgba(247,249,252,0.92)",
    color: themeColors.textMuted,
    pointerEvents: "none",
    backdropFilter: "blur(1px)",
  }), [themeColors.textMuted, themeInfo.theme]);
  const panelLoadingTextSx = React.useMemo(() => ({
    px: 1,
    py: 0.5,
    borderRadius: "4px",
    bgcolor: themeInfo.theme === "dark" ? "rgba(0,0,0,0.35)" : "rgba(255,255,255,0.78)",
    color: themeColors.textMuted,
    fontFamily: SHOW4DSTEM_UI_FONT,
    fontSize: 12,
    fontWeight: 600,
    letterSpacing: 0,
  }), [themeColors.textMuted, themeInfo.theme]);
  // Without WebGPU the saved export views stay readable: the chip sits on top
  // of them instead of a frosted cover.
  const renderPanelLoadingOverlay = React.useCallback((label: string, detail = "") => (
    <Box
      data-show4dstem-panel-loading="true"
      data-quantem-load-error={/\bfailed\b/i.test(label) ? "true" : undefined}
      sx={label === "Needs WebGPU"
        ? { ...panelLoadingOverlaySx, bgcolor: "transparent", backdropFilter: "none", alignItems: "flex-start", pt: 1 }
        : panelLoadingOverlaySx}
    >
      <Typography sx={panelLoadingTextSx}>
        {label}
        {detail && <Box component="span" sx={{ display: "block", mt: 0.25, fontSize: 10, fontWeight: 500, maxWidth: 220, overflowWrap: "anywhere" }}>{detail}</Box>}
      </Typography>
    </Box>
  ), [panelLoadingOverlaySx, panelLoadingTextSx]);
  const dpPanelReady = Boolean(displayedDpBytes);
  const viPanelReady = Boolean(
    viGpuVisible
    || (displayedVirtualImageBytes && displayedVirtualImageBytes.byteLength >= shapeRows * shapeCols * 4),
  );
  const dpPanelLoading = offlineBackendLoading && !dpPanelReady;
  const viPanelLoading = offlineBackendLoading && !compareMode && !viPanelReady;
  const fftPanelLoading = offlineBackendLoading && showFft;
  const offlineStatusText = offlineBackendError || offlineBackendStatus;
  const offlineStatusIsError = Boolean(offlineBackendError);
  const offlineStatusIsReady = !offlineStatusIsError && /\bready\b/i.test(offlineStatusText);
  const showOfflineStatus = offline && Boolean(offlineStatusText) && !offlineStatusIsReady;
  const showLocalH5GrantBanner = offline && ((h5SourceAvailable && requireLocalH5Files && !h5LocalFilesGranted)
    || (qemNeedsLocalFiles && !qemLocalFiles));

  const handleHtmlExportSelect = useLatestCallback(handleHtmlExportSelectLatest);
  const dpResetDisabled = dpZoom === 1 && dpPanX === 0 && dpPanY === 0 && roiCenterCol === brightFieldCenterColPx && roiCenterRow === brightFieldCenterRowPx;
  const activePreview = showingLivePreview ? preview : null;
  const previewTitle = activePreview && (isLiveFrame(activePreview.scan)
    ? `Live · frame ${activePreview.scan.slice("live_".length)}`
    : `Live · ${shortScanName(activePreview.scan)}`);
  const canNamePreview = !title || title === "Waiting for acquisition" || title.startsWith("Live · ");
  const displayedTitle = canNamePreview && previewTitle && title !== previewTitle && !title?.startsWith(`${previewTitle} · `)
    ? previewTitle : retainedComparisonTitle(title || "4D-STEM Explorer", compareMode && !preview);
  const shownSource = streamSourceIds[frameIdx];
  const retainedMatches = sourceSelection == null || sourceSelection === (shownSource ?? "");
  const displayedSource = sourcePathForView(preview, previewSource, sourceFolder, sourceFile, retainedMatches, {
    title: displayedTitle, retainedScan: frameNames?.[frameIdx], showingPreview: showingLivePreview,
  });
  // The toolbar and control rows re-render only when their inputs change: a
  // drag that streams new pattern or image bytes leaves their MUI styles alone.
  const headingText = embedded && displayedTitle.startsWith("Live · ")
    ? displayedTitle.replace(" ✓", "") : displayedTitle;
  const liveFrameTitle = React.useMemo(() => splitLiveFrameTitle(headingText), [headingText]);
  const renderPathInHelp = compareMode || (embedded && (streaming
    || displayedTitle.startsWith("Live · ") || displayedTitle === "Waiting for acquisition"));
  const titleHeading = React.useMemo(() => (
    showTitle && <Typography variant="h6" sx={{ ...themedTypography.title, mb: `${SPACING.SM}px`, display: "flex", flexWrap: "wrap", rowGap: "2px", alignItems: "center", minWidth: 0 }}>
      <Box component="span" title={[displayedTitle, displayedSource].filter(Boolean).join("\n")}
        sx={liveFrameTitle
          ? { fontSize: 13, fontWeight: 500, lineHeight: "20px", color: themeColors.textMuted,
              fontVariantNumeric: "tabular-nums", minWidth: 0, overflowWrap: "anywhere" }
          : { minWidth: 0, whiteSpace: "normal", overflowWrap: "anywhere" }}>
        {liveFrameTitle ? <>
          {"Live · frame "}
          <Box component="span" sx={{ display: "inline-block", minWidth: "4ch" }}>{liveFrameTitle.frame}</Box>
          {liveFrameTitle.detail}
        </> : headingText}
      </Box>
      {!renderPathInHelp && <RenderPathBadge colors={themeColors} />}
      {nFrames > 1 && !streaming && !isLiveFrame(frameNames?.[frameIdx]) && !titleNamesScan(title, frameNames?.[frameIdx]) && !titleNamesScan(title, frameLabels?.[frameIdx])
        && <span style={{ fontWeight: "normal", fontSize: 13, marginLeft: 8, opacity: 0.7 }}>({frameLabels && frameLabels.length > frameIdx ? frameLabels[frameIdx] : `${frameDimLabel} ${frameIdx + 1}/${nFrames}`})</span>}
      {panelChromeVisible && <InfoTooltip text={<Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>
        <MetadataSection rows={[
          ["Scan", `${shapeRows} x ${shapeCols}`],
          ["Detector", `${detRows} x ${detCols}`],
          ["Frames", nFrames > 1 ? `${nFrames} ${frameDimLabel}` : "single frame"],
          ["Real space", pixelSize > 0 ? `${formatNumber(pixelSize)} ${unitSymbol(scanUnit)}/px` : ""],
          ["Diffraction", kCalibrated && kPixelSize > 0 ? `${formatNumber(kPixelSize)} ${unitSymbol(kPixelUnit)}/px` : "detector pixels"],
        ]} />
        {renderPathInHelp && <Typography sx={{ fontSize: 11 }}>Display <RenderPathBadge colors={themeColors} /></Typography>}
        <Typography sx={{ fontSize: 11, fontWeight: "bold" }}>Controls</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>DP: Diffraction pattern I(kx,ky) at scan position. Drag to move ROI center.</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>Detector: ROI mask shape defines which DP pixels are integrated for the virtual image.</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>BF/ABF/ADF: Preset detector configurations (bright-field, annular bright-field, annular dark-field).</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>Image: Virtual image, integrated intensity within detector ROI at each scan position.</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>FFT: Spatial frequency content of the virtual image. Auto masks DC and clips to the 99.9th percentile.</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>Smooth: CSS bilinear blit on the VI canvas. No data change; browser smooths the upscale visually. Off = nearest-neighbor.</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>Auto: Percentile contrast (1st-99th). Clips outliers automatically.</Typography>
        <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>Profile: Click two points on DP to draw a line intensity profile.</Typography>
        {nFrames > 1 && <>
          <Typography sx={{ fontSize: 11, fontWeight: "bold", mt: 0.5 }}>Frame playback ({frameDimLabel})</Typography>
          <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>Loop: Loop playback. Bounce: Ping-pong, alternates forward and reverse.</Typography>
          <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>FPS: Adjust playback speed (1-30 frames per second).</Typography>
        </>}
        <Typography sx={{ fontSize: 11, fontWeight: "bold", mt: 0.5 }}>Keyboard</Typography>
        <KeyboardShortcuts items={keyboardShortcutItems} />
      </Box>} theme={themeInfo.theme} />}
    </Typography>
  ), [
    detCols, detRows, displayedTitle, displayedSource, frameDimLabel, frameIdx, frameLabels, frameNames, kCalibrated, kPixelSize, kPixelUnit,
    headingText, keyboardShortcutItems, liveFrameTitle, nFrames, panelChromeVisible, pixelSize, renderPathInHelp, scanUnit, shapeCols, shapeRows,
    showTitle, streaming, themeColors, themeInfo, themedTypography, title
  ]);
  const dpToolbarControls = React.useMemo(() => (
    controlsVisible && <Stack
      direction="row"
      spacing={`${SPACING.SM}px`}
      alignItems="center"
      useFlexGap
      justifyContent="flex-start"
      sx={{ flexWrap: "wrap", rowGap: "2px", minWidth: 0, maxWidth: "100%", whiteSpace: "nowrap" }}
    >
      <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Profile</Typography>
      <Switch checked={profileActive} onChange={(event) => {
        const on = event.target.checked;
        setProfileActive(on);
        if (!on) {
          setProfileLine([]);
          setProfileData(null);
          setHoveredDpProfileEndpoint(null);
          setIsHoveringDpProfileLine(false);
        }
      }} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Diffraction profile" } }} />
      {dpZoom > 1 && <IconButton size="small" aria-label="Pan diffraction" title="Pan diffraction" aria-pressed={dpPanTool}
        onClick={() => setDpPanTool(on => !on)} sx={{ p: 0.25, color: dpPanTool ? themeColors.accent : themeColors.textMuted }}>
        <PanToolOutlinedIcon sx={{ fontSize: 14 }} />
      </IconButton>}
      <Button size="small" sx={compactButton} disabled={dpResetDisabled} onClick={() => { setDpZoom(1); setDpPanX(0); setDpPanY(0); writeRoiCenterModel(brightFieldCenterRowPx, brightFieldCenterColPx); }}>Reset</Button>
      <Button size="small" sx={{ ...compactButton, color: themeColors.accent }} onClick={async () => {
        const canvas = dpCanvasRef.current;
        if (!canvas) return;
        try {
          const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, "image/png"));
          if (!blob) return;
          try { await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]); }
          catch { downloadBlob(blob, "show4dstem_dp.png"); }
        } catch (error) {
          setOfflineBackendError(`Could not copy the DP image: ${String(error)}`);
        }
      }}>Copy</Button>
      {offline && browserSourceAvailable && <Button
        size="small"
        sx={{ ...compactButton, color: h5LocalFilesGranted || qemLocalFiles ? themeColors.accent : themeColors.textMuted }}
        onClick={grantH5LocalFiles}
        title={h5LocalSourceStatus || (qemSourceAvailable ? "Open this viewer's local .qem files" : "Grant local HDF5 master/data files for browser WebGPU load")}
      >
        {qemSourceAvailable ? "Local QEM" : "Local H5"}
      </Button>}
      {exportEnabled && <Button
        size="small"
        sx={{ ...compactButton, color: themeColors.accent }}
        onClick={(event) => setDpExportAnchor(event.currentTarget)}
        disabled={htmlExportBusy}
        title={localHtmlExportStatus || exportStatus || "Export standalone HTML"}
      >
        {htmlExportBusy ? "..." : "HTML"}
      </Button>}
      {exportEnabled && <Menu anchorEl={dpExportAnchor} open={Boolean(dpExportAnchor)} onClose={() => setDpExportAnchor(null)} anchorOrigin={{ vertical: "bottom", horizontal: "left" }} transformOrigin={{ vertical: "top", horizontal: "left" }} sx={{ zIndex: 9999 }}>
        <Box sx={{ px: 1.5, pt: 1, pb: 0.25, fontSize: 11, color: themeColors.textMuted, fontWeight: 700 }}>
          HTML report: static PNG, no raw 4D
        </Box>
        <MenuItem onClick={() => handleHtmlExportSelect("report", "uint8", reportDetectorBin, reportScanBin, "unhidden")} sx={{ fontSize: 12 }}>
            Unhidden · scan bin {reportScanBin} · detector bin {reportDetectorBin} ({estimateReportHtmlSize(reportScanBin, "unhidden")})
        </MenuItem>
        {currentPageReportCount > 0 && (
          <MenuItem onClick={() => handleHtmlExportSelect("report", "uint8", reportDetectorBin, detailedReportScanBin, "current_page")} sx={{ fontSize: 12 }}>
            Current page · scan bin {detailedReportScanBin} · detector bin {reportDetectorBin} ({estimateReportHtmlSize(detailedReportScanBin, "current_page")})
          </MenuItem>
        )}
        {starredReportCount > 0 && (
          <MenuItem onClick={() => handleHtmlExportSelect("report", "uint8", reportDetectorBin, detailedReportScanBin, "starred")} sx={{ fontSize: 12 }}>
            Starred · scan bin {detailedReportScanBin} · detector bin {reportDetectorBin} ({estimateReportHtmlSize(detailedReportScanBin, "starred")})
          </MenuItem>
        )}
        <Box sx={{ px: 1.5, pt: 1, pb: 0.25, fontSize: 11, color: themeColors.textMuted, fontWeight: 700 }}>
          HTML interactive raw 4D
        </Box>
        {interactiveHtmlPresets.map((preset) => (
          <MenuItem
            key={`${preset.dtype}-${preset.scanBin}-${preset.detectorBin}`}
            onClick={() => handleHtmlExportSelect("interactive", preset.dtype, preset.detectorBin, preset.scanBin, "unhidden")}
            sx={{ fontSize: 12 }}
          >
            {preset.label} · {preset.dtype} · scan bin {preset.scanBin} · detector bin {preset.detectorBin} ({formatEstimatedHtmlBytes(preset.estimatedBytes)})
          </MenuItem>
        ))}
      </Menu>}
      {directVisible && directEnabled && <Button
        size="small"
        sx={compactButton}
        onClick={(event) => setDpMoreAnchor(event.currentTarget)}
        title="More actions"
      >
        More
      </Button>}
      {directVisible && directEnabled && <Menu
        anchorEl={dpMoreAnchor}
        open={Boolean(dpMoreAnchor)}
        onClose={() => setDpMoreAnchor(null)}
        anchorOrigin={{ vertical: "bottom", horizontal: "left" }}
        transformOrigin={{ vertical: "top", horizontal: "left" }}
        sx={{ zIndex: 9999 }}
        slotProps={{ paper: { sx: { bgcolor: themeColors.bgAlt, backgroundImage: "none", color: themeColors.text, border: `1px solid ${themeColors.border}` } } }}
      >
        <Box sx={{ px: 1.5, py: 1, width: 242, boxSizing: "border-box" }}>
          <Stack direction="row" alignItems="center" sx={{ mb: 0.75, gap: 0.25 }}>
            <Typography sx={{ ...themedTypography.label, color: themeColors.text }}>
              Direct ptycho
            </Typography>
            <InfoTooltip
              theme={themeInfo.theme}
              text={
                <Box sx={{ display: "flex", flexDirection: "column", gap: 0.5 }}>
                  <Typography sx={{ fontSize: 11, lineHeight: 1.35 }}>
                    Direct ptychography computes a phase image from the 4D-STEM diffraction stack using the live backend.
                  </Typography>
                  <Typography sx={{ fontSize: 11, lineHeight: 1.35 }}>
                    Fit: the default is model-based and tilt-corrected, as everywhere in quantem: the direct ptychography model fitted to the data with the sample tilt and depth spread; C10 is then the defocus at mid-depth. Tilt 0 holds the tilt at 0 (tilt=False).
                  </Typography>
                  <Typography sx={{ fontSize: 11, lineHeight: 1.35 }}>
                    Trials controls the aberration search; Refine runs a final local fit. Lock C10 or C12 to pin a coefficient at its slider value during the search. With tilt correction, C12 locks alone only at 0; lock both to fit the tilt and depth alone.
                  </Typography>
                  <Typography sx={{ fontSize: 11, lineHeight: 1.35 }}>
                    Calibration sliders appear below the image after the phase is ready.
                  </Typography>
                </Box>
              }
            />
          </Stack>
          <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 0.75, gap: 1 }}>
            <Typography sx={themedTypography.label}>Trials</Typography>
            <Select
              value={Math.max(0, Math.round(Number(directTrials ?? 200)))}
              onChange={(event) => setDirectTrials(Number(event.target.value))}
              size="small"
              disabled={directBusy}
              sx={{ ...themedSelect, minWidth: 82, fontSize: 10 }}
              MenuProps={themedMenuProps}
            >
              <MenuItem value={0}>0</MenuItem>
              <MenuItem value={20}>20</MenuItem>
              <MenuItem value={50}>50</MenuItem>
              <MenuItem value={100}>100</MenuItem>
              <MenuItem value={200}>200</MenuItem>
            </Select>
          </Stack>
          <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 0.5, gap: 1 }}>
            <Typography sx={themedTypography.label} title="quantem's direct ptychography fits: model-based, tilt-corrected (the default); model-based, tilt held at 0">
              Fit
            </Typography>
            <Select
              value={directMethod}
              onChange={(event) => setDirectTilt(String(event.target.value) === "tilt")}
              size="small"
              disabled={directBusy}
              inputProps={{ "aria-label": "Direct ptycho fit" }}
              sx={{ ...themedSelect, minWidth: 82, fontSize: 10 }}
              MenuProps={themedMenuProps}
            >
              <MenuItem value="tilt">Model, tilt-corrected (default)</MenuItem>
              <MenuItem value="tilt0">Model, tilt 0</MenuItem>
            </Select>
          </Stack>
          <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 0.5, gap: 1 }}>
            <Typography sx={themedTypography.label} title="Local refinement after the search; quantem.gpu picks the optimizer the fit supports">Refine</Typography>
            <Switch
              checked={directRefinement != null}
              slotProps={{ input: { "aria-label": "Direct ptycho refinement" } }}
              onChange={(event) => setDirectRefinement(event.target.checked ? "auto" : null)}
              disabled={directBusy}
              size="small"
              sx={switchStyles.small}
            />
          </Stack>
          <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 0.5, gap: 1 }}>
            <Typography sx={themedTypography.label} title="Pin C10 at its slider value during the aberration search">
              Lock C10 <Box component="span" sx={{ color: themeColors.textMuted }}>{Number(directC10Nm ?? 0).toFixed(0)} nm</Box>
            </Typography>
            <Switch
              checked={Boolean(directLockC10)}
              slotProps={{ input: { "aria-label": "Direct ptycho lock C10" } }}
              onChange={(event) => setDirectLockC10(event.target.checked)}
              disabled={directBusy}
              size="small"
              sx={switchStyles.small}
            />
          </Stack>
          <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 0.5, gap: 1 }}>
            <Typography sx={themedTypography.label} title="Pin C12 and φ12 at their slider values during the aberration search">
              Lock C12 <Box component="span" sx={{ color: themeColors.textMuted }}>{Number(directC12Nm ?? 0).toFixed(0)} nm</Box>
            </Typography>
            <Switch
              checked={Boolean(directLockC12)}
              slotProps={{ input: { "aria-label": "Direct ptycho lock C12" } }}
              onChange={(event) => setDirectLockC12(event.target.checked)}
              disabled={directBusy}
              size="small"
              sx={switchStyles.small}
            />
          </Stack>
          <Typography sx={{ ...themedTypography.label, color: themeColors.textMuted, whiteSpace: "normal", lineHeight: 1.35, mb: 0.75 }}>
            {directBfCountText}
          </Typography>
          {directProgressText && (
            <Typography
              role="status"
              sx={{
                ...themedTypography.label,
                color: directStatusIsFailure
                  ? "#d32f2f"
                  : directBusy
                    ? themeColors.accent
                    : themeColors.textMuted,
                whiteSpace: "normal",
                lineHeight: 1.35,
                mb: 0.75,
              }}
            >
              {directProgressText}
            </Typography>
          )}
          <Typography sx={{ ...themedTypography.label, color: themeColors.textMuted, whiteSpace: "normal", lineHeight: 1.35 }}>
            Default is the tilt-corrected fit: 200 trials with refinement on every detected BF pixel. Full 512 scans can take seconds to about a minute.
          </Typography>
        </Box>
        <MenuItem onClick={() => requestDirect()} disabled={directBusy} sx={{ fontSize: 12 }}>
          Calculate Phase
        </MenuItem>
        {hasDirectCalibrationDownload && (
          <MenuItem onClick={downloadDirectCalibration} disabled={directBusy} sx={{ fontSize: 12 }}>
            Download calibration JSON
          </MenuItem>
        )}
      </Menu>}
      {exportEnabled && (localHtmlExportStatus || exportStatus) && (
        <Typography
          sx={{
            ...themedTypography.label,
            maxWidth: 120,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            color: (localHtmlExportStatus || exportStatus).startsWith("Export failed") ? "#d32f2f" : themeColors.textMuted,
          }}
          title={localHtmlExportStatus || exportStatus}
        >
          {localHtmlExportStatus || exportStatus}
        </Typography>
      )}
      {h5LocalSourceStatus && (
        <Typography
          sx={{
            ...themedTypography.label,
            maxWidth: 140,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            color: h5LocalSourceStatus.includes("failed") || h5LocalSourceStatus.includes("No ")
              ? "#d32f2f"
              : themeColors.textMuted,
          }}
          title={h5LocalSourceStatus}
        >
          {h5LocalSourceStatus}
        </Typography>
      )}
      {directVisible && (directStatus || directBusy) && (
        <Typography
          sx={{
            ...themedTypography.label,
            maxWidth: 140,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            color: directStatusIsFailure
              ? "#d32f2f"
              : directBusy
                ? themeColors.accent
                : themeColors.textMuted,
          }}
          title={directProgressText || "Running direct ptycho..."}
        >
          {directProgressText || "Running direct ptycho..."}
        </Typography>
      )}
    </Stack>
  ), [
    brightFieldCenterColPx, brightFieldCenterRowPx, browserSourceAvailable, controlsVisible,
    currentPageReportCount, detailedReportScanBin, downloadDirectCalibration, dpCanvasRef, dpExportAnchor,
    dpMoreAnchor, dpPanTool, dpResetDisabled, dpZoom, estimateReportHtmlSize, exportEnabled, exportStatus, grantH5LocalFiles,
    h5LocalFilesGranted, h5LocalSourceStatus, handleHtmlExportSelect, hasDirectCalibrationDownload,
    htmlExportBusy, interactiveHtmlPresets, localHtmlExportStatus, offline, profileActive, qemLocalFiles,
    qemSourceAvailable, reportDetectorBin, reportScanBin, requestDirect, setDpExportAnchor,
    setDpMoreAnchor, setDpPanX, setDpPanY, setDpZoom, setHoveredDpProfileEndpoint,
    setIsHoveringDpProfileLine, setOfflineBackendError, setProfileActive, setProfileData, setProfileLine,
    setDirectLockC10, setDirectLockC12, setDirectTrials, setDirectRefinement, setDirectTilt,
    directMethod,
    directBfCountText, directBusy, directC10Nm, directC12Nm, directEnabled, directVisible, directLockC10,
    directLockC12, directTrials, directRefinement, directStatus, directTilt, directProgressText,
    directStatusIsFailure, starredReportCount, themeColors, themeInfo, themedMenuProps, themedSelect,
    themedTypography, title, writeRoiCenterModel
  ]);
  const flipPhaseControl = React.useMemo(() => canFlipPhaseContrast && (
    <Box component="label" title={flipSource === "Direct" ? "Invert the displayed phase contrast"
      : "The other 180° branch of the DPC rotation: the rotation is known modulo 180°, and this branch gives the opposite sign"}
      sx={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
      <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Flip</Typography>
      <Switch checked={flipChosen} onChange={(event) => setFlipPhaseContrast(event.target.checked)}
        size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Flip phase contrast" } }} />
      {dpcSource && shownDpcRotation != null && (
        <Typography sx={{ ...themedTypography.label, fontSize: 10, fontVariantNumeric: "tabular-nums" }}
          title="The scan-to-detector rotation DPC is integrated with: the calibration's, else the least-curl estimate (known modulo 180°). Flip shows the other branch.">
          rot {shownDpcRotation.toFixed(1)}°</Typography>
      )}
    </Box>
  ), [flipSource, canFlipPhaseContrast, dpcSource, flipChosen, setFlipPhaseContrast, shownDpcRotation, themedTypography]);
  const dpControlRows = React.useMemo(() => (
    <Box sx={{ display: "flex", flexDirection: "column", gap: `${SPACING.XS}px`, flex: "1 1 220px", minWidth: 0, justifyContent: "center" }}>
      {/* Row 1: Detector + slider */}
      {roiVirtualDetectorActive && <Box sx={{ ...controlRow, border: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg }}>
        <Select title="Virtual detector aperture" inputProps={{ "aria-label": "Detector" }} value={roiMode || "point"} onChange={(event) => setRoiMode(event.target.value)} size="small" sx={{ ...themedSelect, minWidth: 65, fontSize: 10 }} MenuProps={themedMenuProps}>
          <MenuItem value="point">Point</MenuItem>
          <MenuItem value="circle">Circle</MenuItem>
          <MenuItem value="square">Square</MenuItem>
          <MenuItem value="rect">Rect</MenuItem>
          <MenuItem value="annular">Annular</MenuItem>
        </Select>
        {(roiMode === "circle" || roiMode === "square" || roiMode === "annular") && (
          <>
            <Slider
              getAriaLabel={(index) => roiMode === "annular"
                ? (index === 0 ? "Detector inner radius" : "Detector outer radius") : "Detector aperture size"}
              value={roiMode === "annular" ? [roiRadiusInner, roiRadius] : [roiRadius]}
              onChange={(_, value) => {
                beginDpRoiInteraction();
                if (roiMode === "annular") {
                  const [inner, outer] = value as number[];
                  sendRoiRadius(Math.min(inner, outer - 1), "inner");
                  sendRoiRadius(Math.max(outer, inner + 1));
                } else {
                  const next = Array.isArray(value) ? value[0] : value;
                  sendRoiRadius(next);
                }
                requestCompareViLive();
              }}
              onChangeCommitted={finishDpRoiInteraction}
              min={1}
              max={Math.min(detRows, detCols) / 2}
              size="small"
              sx={{ ...sliderStyles.small, width: roiMode === "annular" ? 67 : 47, mx: 1 }}
            />
            <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>
              {roiMode === "annular" ? `${Math.round(roiRadiusInner)}-${Math.round(roiRadius)}px` : `${Math.round(roiRadius)}px`}
            </Typography>
          </>
        )}
      </Box>}
      {/* Row 2: Color + Scale + Colorbar */}
      <Box sx={{ ...controlRow, border: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg }}>
        <Select title="Colormap" inputProps={{ "aria-label": "Colormap" }} value={dpColormap} onChange={(event) => setDpColormap(String(event.target.value))} size="small" sx={{ ...themedSelect, minWidth: 65, fontSize: 10 }} MenuProps={themedMenuProps}>
          {COLORMAP_OPTIONS}
        </Select>
        <ScaleToggle value={dpScaleMode} onChange={setDpScaleMode} name="Diffraction" />
        <Box component="label" sx={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
          <Typography sx={{ ...themedTypography.label, fontSize: 10 }} title="Colorbar">bar</Typography>
          <Switch checked={showDpColorbar} onChange={(event) => setShowDpColorbar(event.target.checked)} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Diffraction colorbar" } }} />
        </Box>
        {flipPhaseControl}
        {maskedPixels?.length ? <>
          <Typography sx={{ ...themedTypography.label, fontSize: 10 }} title={`The ${maskedPixels.length} detector pixels the mask excluded, filled with their neighbours\u2019 median`}>Masked</Typography>
          <Switch checked={!!showMaskedPixels} onChange={(event) => setShowMaskedPixels(event.target.checked)} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Masked detector pixels" } }} />
        </> : null}
      </Box>
    </Box>
  ), [
    beginDpRoiInteraction, detCols, detRows, dpColormap, dpScaleMode, finishDpRoiInteraction, flipPhaseControl,
    requestCompareViLive, roiMode, roiRadius, roiRadiusInner, roiVirtualDetectorActive, setDpColormap, setDpScaleMode, setRoiMode,
    sendRoiRadius, setShowDpColorbar, showDpColorbar, maskedPixels, showMaskedPixels, setShowMaskedPixels, themeColors, themedMenuProps,
    themedSelect, themedTypography
  ]);
  const viToolbarControls = React.useMemo(() => (
    controlsVisible && <Stack
      direction="row"
      spacing={`${SPACING.SM}px`}
      alignItems="center"
      useFlexGap
      justifyContent="flex-end"
      sx={{ flexWrap: "wrap", rowGap: "2px", minWidth: 0, maxWidth: "100%" }}
    >
      {compareMode && <>
        <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Cols</Typography>
        <Select
          value={compareCols || 0}
          onChange={(event) => setCompareCols(Number(event.target.value))}
          size="small"
          inputProps={{ "aria-label": "Show4DSTEM multiple columns" }}
          sx={{ ...themedSelect, minWidth: 54, fontSize: 10 }}
          MenuProps={themedMenuProps}
        >
          <MenuItem value={0}>Auto</MenuItem>
          <MenuItem value={1}>1</MenuItem>
          <MenuItem value={2}>2</MenuItem>
          <MenuItem value={3}>3</MenuItem>
          <MenuItem value={4}>4</MenuItem>
          <MenuItem value={5}>5</MenuItem>
        </Select>
        <Tooltip title={compareHiddenCount > 0 ? `${compareHiddenCount} hidden panel${compareHiddenCount === 1 ? "" : "s"}` : "No hidden panels"}>
          <Button
            size="small"
            aria-label="Show4DSTEM hidden multiple panels"
            className="show4dstem-compare-hidden-menu"
            onClick={(event) => setCompareHiddenMenuAnchor(event.currentTarget)}
            startIcon={<VisibilityOffIcon sx={{ fontSize: 14 }} />}
            sx={{
              ...compactButton,
              minWidth: 64,
              px: 0.75,
              color: compareHiddenCount > 0 ? themeColors.accent : themeColors.textMuted,
              "& .MuiButton-startIcon": { mr: 0.25, ml: 0 },
            }}
          >
            {compareHiddenCount > 0 ? `Hidden ${compareHiddenCount}` : "Hidden"}
          </Button>
        </Tooltip>
        <Menu
          anchorEl={compareHiddenMenuAnchor}
          open={Boolean(compareHiddenMenuAnchor)}
          onClose={() => setCompareHiddenMenuAnchor(null)}
          {...themedMenuProps}
          slotProps={{ ...themedMenuProps.slotProps, list: { "aria-label": "Show4DSTEM hidden multiple panels menu" } }}
        >
          {compareHiddenPanelItems.length === 0 ? (
            <MenuItem disabled>No hidden panels</MenuItem>
          ) : (
            compareHiddenPanelItems.map(({ idx, label }) => (
              <MenuItem
                key={idx}
                aria-label={`Show Show4DSTEM multiple panel ${idx + 1}`}
                onClick={() => showCompareFrame(idx)}
              >
                Show {label}
              </MenuItem>
            ))
          )}
          {compareHiddenPanelItems.length > 1 && (
            <MenuItem
              aria-label="Show all Show4DSTEM multiple panels"
              onClick={() => {
                setCompareHiddenPanels([]);
                setCompareHiddenMenuAnchor(null);
              }}
            >
              Show all
            </MenuItem>
          )}
        </Menu>
      </>}
      <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>FFT</Typography>
      <Switch checked={showFft} onChange={(event) => setShowFft(event.target.checked)} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Image FFT" } }} />
      {!compareMode && <>
        <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Profile</Typography>
        <Switch checked={viProfileActive} onChange={(event) => {
          const on = event.target.checked;
          setViProfileActive(on);
          if (!on) {
            setViProfilePoints([]);
            setHoveredViProfileEndpoint(null);
            setIsHoveringViProfileLine(false);
          }
        }} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Image profile" } }} />
        {viZoom > 1 && !regionMapSize && <IconButton size="small" aria-label="Pan image" title="Pan image" aria-pressed={viPanTool}
          onClick={() => setViPanTool(on => !on)} sx={{ p: 0.25, color: viPanTool ? themeColors.accent : themeColors.textMuted }}>
          <PanToolOutlinedIcon sx={{ fontSize: 14 }} />
        </IconButton>}
        <Button size="small" sx={compactButton} disabled={viZoom === 1 && viPanX === 0 && viPanY === 0} onClick={() => { setViZoom(1); setViPanX(0); setViPanY(0); }}>Reset</Button>
        <Button size="small" sx={{ ...compactButton, color: themeColors.accent }} onClick={async () => {
          let canvas: HTMLCanvasElement | null = null;
          try {
            canvas = await getActiveViCanvas();
            if (!canvas) return;
            const captured = canvas;
            const blob = await new Promise<Blob | null>(resolve => captured.toBlob(resolve, "image/png"));
            if (!blob) return;
            await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
          } catch {
            canvas?.toBlob((blob) => { if (blob) downloadBlob(blob, "show4dstem_vi.png"); }, "image/png");
          }
        }}>Copy</Button>
      </>}
    </Stack>
  ), [
    compareCols, compareHiddenCount, compareHiddenMenuAnchor, compareHiddenPanelItems, compareMode,
    controlsVisible, getActiveViCanvas, regionMapSize, setCompareCols, setCompareHiddenMenuAnchor, setCompareHiddenPanels,
    setHoveredViProfileEndpoint, setIsHoveringViProfileLine, setShowFft, setViPanX, setViPanY,
    setViProfileActive, setViProfilePoints, setViZoom, showCompareFrame, showFft, themeColors,
    themedMenuProps, themedSelect, themedTypography, title, viPanTool, viPanX, viPanY, viProfileActive, viZoom
  ]);
  const viControlRows = React.useMemo(() => (
    <Box sx={{ display: "flex", flexDirection: "column", gap: `${SPACING.XS}px`, flex: "0 1 auto", minWidth: 0, justifyContent: "center" }}>
      {/* Row 1: ROI selector */}
      <Box sx={{ ...controlRow, border: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg }}>
        <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Scan ROI</Typography>
        <Select inputProps={{ "aria-label": "Scan region" }} value={viRoiMode || "off"} onChange={(event) => setViRoiMode(event.target.value)} size="small" sx={{ ...themedSelect, minWidth: 60, fontSize: 10 }} MenuProps={themedMenuProps}>
          <MenuItem value="off">Off</MenuItem>
          <MenuItem value="circle">Circle</MenuItem>
          <MenuItem value="square">Square</MenuItem>
          <MenuItem value="rect">Rect</MenuItem>
        </Select>
        {viRoiMode && viRoiMode !== "off" && (
          <>
            {(viRoiMode === "circle" || viRoiMode === "square") && (
              <>
                <Slider
                  aria-label="Scan region size"
                  value={viRoiRadius || 5}
                  onChange={(_, value) => setViRoiRadius(value as number)}
                  min={1}
                  max={Math.min(shapeRows, shapeCols) / 2}
                  size="small"
                  sx={{ ...sliderStyles.small, width: 53, mx: 1 }}
                />
                <Typography sx={{ ...themedTypography.value, fontSize: 10, minWidth: 30 }}>
                  {Math.round(viRoiRadius || 5)}px
                </Typography>
              </>
            )}
            <Select inputProps={{ "aria-label": "Scan region reduction" }} value={viRoiReduce || "mean"} onChange={(event) => setViRoiReduce(event.target.value)} size="small" sx={{ ...themedSelect, minWidth: 60, fontSize: 10 }} MenuProps={themedMenuProps}>
              <MenuItem value="mean">Mean</MenuItem>
              <MenuItem value="sum">Sum</MenuItem>
              <MenuItem value="max">Max</MenuItem>
            </Select>
          </>
        )}
        {/* the same line: colormap and scale (11-16: one row saves height under the image) */}
        <Select title="Colormap" inputProps={{ "aria-label": "Colormap" }} value={viColormap} onChange={(event) => setViColormap(String(event.target.value))} size="small" sx={{ ...themedSelect, minWidth: 65, fontSize: 10 }} MenuProps={themedMenuProps}>
          {COLORMAP_OPTIONS}
        </Select>
        <ScaleToggle value={viScaleMode} onChange={setViScaleMode} name="Image" />
        <Box component="label" sx={{ display: "inline-flex", alignItems: "center", gap: "2px" }}>
          <Typography sx={{ ...themedTypography.label, fontSize: 10 }} title="CSS bilinear interpolation. Same data, browser smooths visually.">Smooth</Typography>
          <Switch checked={viSmooth} onChange={(event) => setViSmooth(event.target.checked)} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "Image smoothing" } }} />
        </Box>
      </Box>
    </Box>
  ), [
    setViColormap, setViRoiMode, setViRoiRadius, setViRoiReduce, setViScaleMode, setViSmooth, shapeCols, shapeRows,
    themeColors, themedMenuProps, themedSelect, themedTypography, viColormap, viRoiMode, viRoiRadius,
    viRoiReduce, viScaleMode, viSmooth
  ]);
  // View and the Dataset controls: one row. While a scan streams the view stays on the scan arriving: the row is
  // hidden in place, so nothing moves when a scan starts or ends. Embedded in a host panel the row is under the
  // title, above the pattern and the image, on one line, its room kept from the first scan on (11-18: under the
  // image it was below the fold of the scanning GUI); elsewhere it is under the image, no wider than it.
  const scanChoiceHidden = (streaming && !preview?.frozen) || keptFrames <= 1;
  const scanChoiceRows = controlsVisible && (nFrames > 1 || embedded) && (<Box data-show4dstem-scan-rows aria-hidden={scanChoiceHidden || undefined}
        sx={{ minWidth: 0, maxWidth: "100%", ...(scanChoiceHidden ? { visibility: "hidden", pointerEvents: "none" } : undefined) }}>
        <Box sx={{ ...controlRow, minWidth: 0, maxWidth: "100%", flexWrap: "wrap", columnGap: `${SPACING.XS}px`, rowGap: "2px", ...(embedded ? { mb: `${SPACING.XS}px` } : { mt: `${SPACING.XS}px` }), border: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg }}>
          <Typography sx={{ ...themedTypography.label, fontSize: 10, flexShrink: 0 }}>View</Typography>
          <Select
            value={showingLivePreview ? "single" : viewMode}
            onChange={(event) => { returnToRetained(); setViewMode(String(event.target.value)); }}
            size="small"
            inputProps={{ "aria-label": "Show4DSTEM view mode" }}
            sx={{ ...themedSelect, minWidth: 72, fontSize: 10, ...(embedded ? { flexShrink: 0 } : {}) }}
            MenuProps={themedMenuProps}
          >
            <MenuItem value="single">Single</MenuItem>
            <MenuItem value="multiple">Multiple</MenuItem>
          </Select>
          {compareMode && (
            <>
              <Typography sx={{ ...themedTypography.label, fontSize: 10, flexShrink: 0 }}>DP</Typography>
              <Select
                value={compareDpMode || "average"}
                onChange={(event) => setCompareDpMode(String(event.target.value))}
                size="small"
                inputProps={{ "aria-label": "Show4DSTEM multiple DP source" }}
                sx={{ ...themedSelect, minWidth: 82, fontSize: 10 }}
                MenuProps={themedMenuProps}
              >
                <MenuItem value="average">Average</MenuItem>
                <MenuItem value="selected">Selected</MenuItem>
                <MenuItem value="all">All (live)</MenuItem>
              </Select>
              <Tooltip title={compareAllGroups ? "Switch to Paged to reorder panels" : compareReorderMode ? "Finish reordering" : "Reorder multiple panels"}>
                <IconButton
                  size="small"
                  aria-label="Show4DSTEM multiple reorder"
                  className="show4dstem-compare-reorder"
                  disabled={compareAllGroups}
                  onClick={() => {
                    setCompareReorderMode((value) => !value);
                    setComparePendingMoveFrame(null);
                    setCompareDraggingFrame(null);
                  }}
                  sx={{ color: compareAllGroups ? themeColors.textMuted : compareReorderMode ? themeColors.accent : themeColors.textMuted, p: 0.25 }}
                >
                  <DragIndicatorIcon sx={{ fontSize: 17 }} />
                </IconButton>
              </Tooltip>
              <Button
                size="small"
                sx={compactButton}
                className="show4dstem-compare-reset"
                disabled={
                  !(comparePanelOrder || []).length
                  && !(compareHiddenPanels || []).length
                  && !(compareStarredPanels || []).length
                  && !compareAllGroups
                  && activeComparePageIdx === 0
                }
                onClick={resetComparePanelState}
              >
                Reset
              </Button>
            </>
          )}
          {!compareMode && <>
          <Typography sx={{ ...themedTypography.label, fontSize: 10, flexShrink: 0 }}>{frameDimLabel}:</Typography>
          <Stack direction="row" spacing={0} sx={{ flexShrink: 0 }}>
            <IconButton size="small" aria-label="Show4DSTEM play frames backward" onClick={() => { setFrameReverse(true); setFramePlaying(true); }} sx={{ color: frameReverse && framePlaying ? themeColors.accent : themeColors.textMuted, p: 0.25 }}>
              <FastRewindIcon sx={{ fontSize: 18 }} />
            </IconButton>
            <IconButton size="small" aria-label={framePlaying ? "Show4DSTEM pause frames" : "Show4DSTEM play frames"} onClick={() => setFramePlaying(!framePlaying)} sx={{ color: themeColors.accent, p: 0.25 }}>
              {framePlaying ? <PauseIcon sx={{ fontSize: 18 }} /> : <PlayArrowIcon sx={{ fontSize: 18 }} />}
            </IconButton>
            <IconButton size="small" aria-label="Show4DSTEM play frames forward" onClick={() => { setFrameReverse(false); setFramePlaying(true); }} sx={{ color: !frameReverse && framePlaying ? themeColors.accent : themeColors.textMuted, p: 0.25 }}>
              <FastForwardIcon sx={{ fontSize: 18 }} />
            </IconButton>
            <IconButton size="small" aria-label="Show4DSTEM stop frames" onClick={() => { setFramePlaying(false); setFrameIdx(0); }} sx={{ color: themeColors.textMuted, p: 0.25 }}>
              <StopIcon sx={{ fontSize: 16 }} />
            </IconButton>
          </Stack>
          <Slider value={chosenFrameIdx} onChange={(_, value) => { setFramePlaying(false); setFrameIdx(value as number); }} min={0} max={Math.max(0, nFrames - 1)} size="small" aria-label={frameSliderAriaLabel} sx={{ flex: "0 1 auto", width: 200, minWidth: 60, maxWidth: "100%", "& .MuiSlider-thumb": { width: 10, height: 10 } }} />
          <Typography sx={{ ...themedTypography.value, minWidth: 16, textAlign: "right", flexShrink: 0, whiteSpace: "nowrap", mr: "10px" }}>{frameLabels && frameLabels.length > frameIdx ? frameLabels[frameIdx] : `${frameIdx + 1}/${nFrames}`}</Typography>
          {/* The rate reads "5 fps" after its slider: with "fps" right after the dataset's label, "11 fps" read as the rate */}
          <Slider value={frameFps} min={1} max={30} step={1} onChange={(_, value) => setFrameFps(value as number)} size="small" aria-label="Frames per second" sx={{ ...sliderStyles.small, width: 35, flexShrink: 0 }} />
          <Typography sx={{ ...themedTypography.label, fontSize: 10, color: themeColors.textMuted, minWidth: 34, flexShrink: 0, whiteSpace: "nowrap" }}>{Math.round(frameFps)} fps</Typography>
          <Typography sx={{ ...themedTypography.label, fontSize: 10, color: themeColors.textMuted, flexShrink: 0 }}>Loop</Typography>
          <Switch size="small" checked={frameLoop} onChange={() => setFrameLoop(!frameLoop)} sx={{ ...switchStyles.small, flexShrink: 0 }} slotProps={{ input: { "aria-label": "Loop frames" } }} />
          <Typography sx={{ ...themedTypography.label, fontSize: 10, color: themeColors.textMuted, flexShrink: 0 }}>Bounce</Typography>
          <Switch size="small" checked={frameBoomerang} onChange={() => setFrameBoomerang(!frameBoomerang)} sx={{ ...switchStyles.small, flexShrink: 0 }} slotProps={{ input: { "aria-label": "Bounce frames" } }} />
          </>}
        </Box>
      </Box>);
  if (nFrames === 0 && !liveImage) {
    const waiting = embedded && displayedTitle === "Waiting for acquisition";
    return (
      <Box ref={rootRef} className="show4dstem-root" sx={{ p: "4px", bgcolor: themeColors.bg, color: themeColors.text }}>
        {!waiting && titleHeading}
        <Typography role="status" sx={themedTypography.label}>
          {waiting ? "Waiting for acquisition…" : "No acquired patterns. Images appear when the detector starts sending data."}
        </Typography>
      </Box>
    );
  }
  return (
    <Box
      ref={rootRef}
      className="show4dstem-root"
      tabIndex={0}
      onKeyDown={handleKeyDown}
      onMouseDownCapture={handleRootMouseDownCapture}
      onDragOver={onLocalDragOver}
      onDrop={onLocalDrop}
      sx={{ p: embedded ? 0 : "4px", bgcolor: themeColors.bg, color: themeColors.text, outline: "none", borderRadius: "2px", width: "100%", maxWidth: "100%", boxSizing: "border-box", "@media (max-width: 700px)": { p: 0, overflowX: "hidden", ".jp-OutputArea-output &, .jp-OutputArea-child &": { width: "calc(100vw - 96px)", maxWidth: "calc(100vw - 96px)" } } }}
    >
      <input
        ref={h5LocalInputRef}
        type="file"
        multiple
        accept={qemSourceAvailable ? ".qem" : ".h5,.hdf5"}
        onChange={onH5LocalInput}
        style={{ display: "none" }}
        {...(qemSourceAvailable ? {} : { webkitdirectory: "", directory: "" })}
      />
      {/* HEADER */}
      {/* Embedded in a host panel, the look-back row sits on the title's line, right of it, so its room (kept from the
          first scan, nothing jumps when a second arrives) costs no band of its own (11-18: an empty 38 px strip under
          the title); in a window too narrow for both it wraps under the title. */}
      {embedded ? <Box data-show4dstem-title-line sx={{ display: "flex", alignItems: "center", flexWrap: "wrap",
          columnGap: `${SPACING.MD}px`, mb: `${SPACING.SM}px`, "& > h6": { mb: 0, flex: "0 1 auto" },
          "& [data-show4dstem-scan-rows] > div": { mb: 0 } }}>
          {titleHeading}
          {scanChoiceRows}
        </Box> : titleHeading}
      {preview?.frozen && keptFrames > 0 && !sizeGroups?.length && (
        <Button size="small" sx={compactButton} onClick={returnToRetained}>Show retained scan</Button>
      )}
      {sizeGroups && sizeGroups.length > 1 && (
        <Box role="tablist" aria-label="Scan size" sx={{ display: "flex", flexWrap: "wrap", gap: "4px", mb: `${SPACING.SM}px` }}>
          {sizeGroups.map((label, index) => (
            <Box key={label} role="tab" tabIndex={0} aria-selected={index === sizeGroup}
              title="The scans of this size: one grid shares one scan and detector size"
              onClick={() => chooseSizeGroup(index)}
              onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); chooseSizeGroup(index); } }}
              sx={{ px: "8px", py: "2px", fontSize: 12, borderRadius: "3px", cursor: "pointer", userSelect: "none",
                    border: `1px solid ${index === sizeGroup ? themeColors.accent : themeColors.border}`,
                    bgcolor: index === sizeGroup ? themeColors.accent : "transparent",
                    color: index === sizeGroup ? themeColors.bg : themeColors.text }}>
              {label}
            </Box>
          ))}
        </Box>
      )}
      {showOfflineStatus && (
        <Box
          role="status"
          data-testid="show4dstem-offline-status"
          data-quantem-load-error={offlineStatusIsError ? "true" : undefined}
          sx={{
            mb: `${SPACING.SM}px`,
            px: 1,
            py: 0.25,
            border: `1px solid ${offlineStatusIsError ? "#d32f2f" : themeColors.border}`,
            bgcolor: themeColors.controlBg,
            ...themedTypography.label,
            color: offlineStatusIsError ? "#d32f2f" : themeColors.textMuted,
            width: "fit-content",
            maxWidth: "100%",
            lineHeight: 1.35,
            overflowWrap: "anywhere",
          }}
        >
          {offlineBackendError === OFFLINE_NEEDS_WEBGPU ? offlineStatusText : offlineStatusIsError ? `Show4DSTEM load failed: ${offlineStatusText}` : offlineStatusText}
        </Box>
      )}
      {showLocalH5GrantBanner && (
        <Box
          role="status"
          data-testid="show4dstem-local-h5-grant"
          sx={{
            mb: `${SPACING.SM}px`,
            px: 1,
            py: 0.75,
            border: `1px solid ${themeColors.border}`,
            bgcolor: themeColors.controlBg,
            color: themeColors.text,
            display: "flex",
            alignItems: "center",
            gap: 1,
            flexWrap: "wrap",
            maxWidth: "100%",
            boxSizing: "border-box",
          }}
        >
          <Typography sx={{ ...themedTypography.label, color: themeColors.text }}>
            {localH5FolderName
              ? qemSourceAvailable
                ? `No server needed - click Open data folder and select the .qem files in "${localH5FolderName}/qem", or drop that folder here.`
                : `No server needed - click Open data folder, then select "${localH5FolderName}".`
              : `No server needed - grant this page access to its exported ${qemSourceAvailable ? "QEM" : "HDF5"} folder.`}
          </Typography>
          {h5LocalSourceStatus && (
            <Typography sx={{ ...themedTypography.label, color: h5LocalSourceStatus.includes("No ") ? "#d32f2f" : themeColors.textMuted }}>
              {h5LocalSourceStatus}
            </Typography>
          )}
          <Typography sx={{ ...themedTypography.label, color: themeColors.textMuted, fontSize: 11 }}>
            Alternative: double-click Show4DSTEM.command.
          </Typography>
          <Button
            size="small"
            variant="outlined"
            onClick={grantH5LocalFiles}
            sx={{ ...compactButton, color: themeColors.accent }}
            data-show4dstem-open-folder
          >
            Open data folder
          </Button>
        </Box>
      )}
      {/* MAIN CONTENT: DP | VI | FFT (three columns when FFT shown) */}
      <Stack
        ref={mainRowRef}
        direction="row"
        sx={{
          gap: `${panelGap}px`,
          flexWrap: "wrap",
          alignItems: "flex-start",
          maxWidth: "100%",
          overflowX: "hidden",
          "@media (max-width: 700px)": {
            flexDirection: "column",
            alignItems: "stretch",
            gap: mobileTightLayout ? 0 : "4px",
            "& > :not(style) + :not(style)": {
              marginLeft: "0 !important",
              marginTop: 0,
            },
          },
        }}
      >
        {/* LEFT COLUMN: DP Panel */}
        <Box sx={{ width: squarePanelWidth, maxWidth: "100%", ...mobilePanelSx }}>
          {/* DP Header */}
          {/* One row, the same height as the image header, so the two canvases line up; the cursor
              readout already gives the scan position and k (also on hover here). */}
          <Stack direction="row" justifyContent="flex-start" alignItems="center" sx={{ ...panelHeaderSx, flexWrap: "wrap", minWidth: 0, maxWidth: "100%" }}
            ref={dpHeader} title={dpHeaderTitle()}>
            {dpToolbarControls}
          </Stack>

          {/* DP Canvas */}
          <Box sx={{ ...container.imageBox, width: "100%", maxWidth: canvasSize, aspectRatio: "1 / 1", height: "auto", touchAction: "none", ...mobileImageBoxSx }}>
            <canvas data-quantem-scientific-output="show4dstem-diffraction-pattern" ref={dpCanvasRef} width={detCols} height={detRows} style={{ position: "absolute", width: "100%", height: "100%", imageRendering: "pixelated" }} />
            <canvas
              ref={dpOverlayRef} width={detCols} height={detRows}
              title="Scroll to zoom. Alt/Option-drag to pan."
              onPointerDown={handleDpMouseDown} onPointerMove={handleDpMouseMove}
              onPointerUp={handleDpMouseUp} onPointerCancel={handleDpMouseUp} onPointerLeave={handleDpMouseLeave}
              onLostPointerCapture={event => panelPan.dp.release(event)}
              onWheel={createZoomHandler(setDpZoom, setDpPanX, setDpPanY, dpViewRef, dpOverlayRef, true)}
              onDoubleClick={handleDpDoubleClick}
              onTouchStart={handlePanelTouchStart("dp")}
              onTouchMove={handlePanelTouchMove("dp")}
              onTouchEnd={handlePanelTouchEnd}
              onTouchCancel={handlePanelTouchEnd}
              style={{
                position: "absolute",
                width: "100%",
                height: "100%",
                touchAction: "none",
                cursor: dpPanTool ? (panelPan.dp.active ? "grabbing" : "grab") : (draggingDpProfileEndpoint !== null || isDraggingDpProfileLine)
                  ? "grabbing"
                  : (profileActive && (hoveredDpProfileEndpoint !== null || isHoveringDpProfileLine))
                    ? "grab"
                    : isHoveringResize || isDraggingResize
                      ? "nwse-resize"
                      : "crosshair",
              }}
            />
            <canvas ref={dpUiRef} width={canvasSize * DPR} height={canvasSize * DPR} style={{ position: "absolute", width: "100%", height: "100%", pointerEvents: "none" }} />
            {(dpPanelLoading || offlineBackendError) && renderPanelLoadingOverlay(
              offlineBackendError === OFFLINE_NEEDS_WEBGPU ? "Needs WebGPU" : offlineBackendError ? "Show4DSTEM load failed" : "Loading DP",
            )}
            {panelChromeVisible && cursorInfo && cursorInfo.panel === "DP" && (
              <Box sx={{ position: "absolute", top: 3, right: 3, bgcolor: "rgba(0,0,0,0.35)", px: 0.5, py: 0.15, pointerEvents: "none", minWidth: 100, textAlign: "right" }}>
                <Typography sx={{ fontSize: 9, fontVariantNumeric: "tabular-nums", color: "rgba(255,255,255,0.7)", whiteSpace: "nowrap", lineHeight: 1.2 }}>
                  ({cursorInfo.row}, {cursorInfo.col}) {formatNumber(cursorInfo.value)}
                </Typography>
              </Box>
            )}
            {panelChromeVisible && <Box data-show4dstem-resize="dp" aria-label="Resize diffraction panel" onPointerDown={event => handleCanvasResizeStart(event, "dp")} sx={{ position: "absolute", bottom: 0, right: 0, width: 16, height: 16, cursor: "nwse-resize", opacity: 0.6, touchAction: "none", "@media (pointer: coarse)": { opacity: 0.9, "&::before": { content: '""', position: "absolute", inset: -14 } }, background: `linear-gradient(135deg, transparent 50%, ${themeColors.accent} 50%)`, "&:hover": { opacity: 1 } }} />}
          </Box>

          {/* DP Stats Bar */}
          {showSettledStats && dpPanelReady && hasImageStats(dpStats) && (
            <Box sx={{ ...statsBarSx, ...hideBetweenPanelsOnMobileSx }}>
              <Typography sx={statsTextSx}>Mean <Box component="span" sx={statsValueSx}>{formatStat(dpStats[0])}</Box></Typography>
              {/* no Min: detector counts start at 0, and the row then fits one line beside the image buttons */}
              <Typography sx={statsTextSx}>Max <Box component="span" sx={statsValueSx}>{formatStat(dpStats[2])}</Box></Typography>
              <Typography sx={statsTextSx}>Std <Box component="span" sx={statsValueSx}>{formatStat(dpStats[3])}</Box></Typography>
            </Box>
          )}
          {controlsVisible && !dpPanelLoading && (dpStats?.length === 4 || hasViProductSources) && (
            <Box role="group" aria-label="Image source"
              onPointerLeave={(event) => { if (event.pointerType === "mouse") previewHover.leaveGroup(); }}
              sx={{ ...statsBarSx, mt: 0, minHeight: 0,
              columnGap: "var(--source-gap)", "--source-gap": embedded ? "8px" : "12px",
              "@media (max-width: 700px)": { ...statsBarSx["@media (max-width: 700px)"], columnGap: "var(--source-gap)", "--source-gap": "6px" } }}>
              {HOVER_PRESETS.map((preset) => (
                <Typography key={preset} component="button" type="button" {...previewEvents(preset)}
                  aria-pressed={selectedPreset === preset}
                  onClick={() => { previewHover.clear(); requestViPreset(preset); }}
                  sx={viSourceButtonSx(preset, selectedPreset === preset)}>{preset.toUpperCase()}</Typography>
              ))}
              {viProductSourceOptions.map((source) => (
                <Typography key={source} component="button" type="button" {...previewEvents(source)}
                  aria-pressed={selectedViSource === source}
                  onClick={() => { previewHover.clear(); setViSource(source); }}
                  sx={viSourceButtonSx(source, selectedViSource === source)}>
                  {viSourceLabel(source)}
                </Typography>
              ))}
            </Box>
          )}

          {/* Profile sparkline */}
          {profileActive && (
            <Box sx={{ mt: `${SPACING.XS}px`, width: "100%", maxWidth: canvasSize, boxSizing: "border-box", ...mobileImageBoxSx }}>
              <canvas
                ref={profileCanvasRef}
                onMouseMove={handleProfileMouseMove}
                onMouseLeave={handleProfileMouseLeave}
                style={{ width: "100%", height: profileHeight, display: "block", border: `1px solid ${themeColors.border}`, borderBottom: "none", cursor: "crosshair" }}
              />
              <Box
                onPointerDown={(event) => {
                  event.preventDefault();
                  setIsResizingProfile(true);
                  profileResizeStart.current = { startY: event.clientY, startHeight: profileHeight };
                }}
                sx={{ width: "100%", height: 4, cursor: "ns-resize", position: "relative", touchAction: "none", "@media (pointer: coarse)": { "&::before": { content: '""', position: "absolute", left: 0, right: 0, top: -20, bottom: -20 } }, borderTop: `1px solid ${themeColors.border}`, borderLeft: `1px solid ${themeColors.border}`, borderRight: `1px solid ${themeColors.border}`, borderBottom: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg, "&:hover": { bgcolor: themeColors.accent } }}
              />
            </Box>
          )}

          {/* DP Controls - two rows with histogram on right */}
          {controlsVisible && (
            <>
              <Button
                size="small"
                onClick={() => setMobileDpOptionsOpen(open => !open)}
                sx={mobileOptionToggleSx}
                endIcon={mobileDpOptionsOpen ? <KeyboardArrowUpIcon fontSize="small" /> : <KeyboardArrowDownIcon fontSize="small" />}
              >
                <Box component="span">Pattern options</Box>
                <Box component="span" sx={mobileOptionSummarySx}>{dpOptionSummary}</Box>
              </Button>
              <Box sx={mobileOptionsPanelSx(mobileDpOptionsOpen)}>
                <Box sx={mobileOptionsContentSx}>
                  {/* Left: two rows of controls */}
                  {dpControlRows}
                  {/* Right: Histogram spanning both rows */}
                  <Box sx={histogramBesideSx}>
                    {contrastRangeMenu("Pattern", contrastRangeChoice(dpPercentiles, dpVminPct, dpVmaxPct), chooseDpContrastRange)}
                    <Histogram data={dpHistogramData} vminPct={dpVminPct} vmaxPct={dpVmaxPct} onRangeChange={moveDpContrastHandles} width={110} height={40} sliderInset={6} theme={themeInfo.theme} dataMin={dpStats[1]} dataMax={dpStats[2]}
                      fixedRange={traitDpVmin != null && traitDpVmax != null ? [traitDpVmin, traitDpVmax] : undefined} />
                  </Box>
                </Box>
              </Box>
            </>
          )}
        </Box>

        {/* SECOND COLUMN: VI Panel */}
        <Box sx={{ width: regionMapSize ? `min(${viCanvasSize}px, 100%)` : viPanelWidth, maxWidth: "100%", ...mobilePanelSx }}>
          {/* VI Header */}
          <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ ...panelHeaderSx, ...hideBetweenPanelsOnMobileSx }}>
            <Stack direction="row" alignItems="center" spacing={`${SPACING.SM}px`} sx={{ minWidth: 0, flexWrap: "nowrap" }}>
              <Typography noWrap title={`${compareMode ? "Multiple " : ""}${imageSourceLabel}${viFactor > 1 ? ` upsampled ${viFactor}×` : ""} | ${viGridLabel}`}
                sx={{ ...themedTypography.label, color: themeColors.textMuted, minWidth: 0 }}>
                {imageSourceLabel}{!compareMode && !directPending && activeViSource === "Direct" && preview?.completedGeneration &&
                  <span aria-label="Direct phase source" ref={viPhaseOriginLabelRef} />}
                {viFactor > 1 ? ` ${viFactor}×` : ""}{compareMode ? ` · ${viGridLabel}` : ` | ${viGridLabel} | ${detRows}×${detCols}`}
              </Typography>
              {controlsVisible && compareMode && activeComparePageCount > 1 && (
                <Box sx={{ display: "flex", alignItems: "center", gap: 0.35, flexShrink: 0 }}>
                  <Typography sx={{ ...themedTypography.label, fontSize: 10, flexShrink: 0 }}>Group</Typography>
                  <Box
                    role="group"
                    aria-label="Show4DSTEM multiple group mode"
                    sx={{
                      display: "flex",
                      alignItems: "center",
                      border: `1px solid ${themeColors.border}`,
                      bgcolor: themeColors.controlBg,
                      height: 22,
                      overflow: "hidden",
                    }}
                  >
                    {[
                      ["paged", "Paged"],
                      ["all", "All"],
                    ].map(([value, label]) => {
                      const active = compareAllGroups ? value === "all" : value === "paged";
                      return (
                        <Button
                          key={value}
                          size="small"
                          aria-label={`Use ${label.toLowerCase()} Show4DSTEM multiple groups`}
                          aria-pressed={active}
                          onClick={() => {
                            setCompareGroupMode(value);
                          }}
                          sx={{
                            ...compactButton,
                            minWidth: 38,
                            height: 20,
                            px: 0.5,
                            borderRadius: 0,
                            color: active ? "#fff" : themeColors.textMuted,
                            bgcolor: active ? themeColors.accent : "transparent",
                            "&:hover": { bgcolor: active ? themeColors.accent : themeColors.bgAlt },
                          }}
                        >
                          {label}
                        </Button>
                      );
                    })}
                  </Box>
                  {!compareAllGroups && <>
                  <IconButton
                    size="small"
                    aria-label="Previous Show4DSTEM multiple group"
                    disabled={activeComparePageIdx <= 0}
                    onClick={() => {
                      requestComparePage(activeComparePageIdx - 1);
                    }}
                    sx={{ color: activeComparePageIdx <= 0 ? themeColors.textMuted : themeColors.accent, p: 0.2 }}
                  >
                    <FastRewindIcon sx={{ fontSize: 15 }} />
                  </IconButton>
                  <Box
                    role="group"
                    aria-label="Show4DSTEM multiple groups"
                    sx={{
                      display: "flex",
                      alignItems: "center",
                      border: `1px solid ${themeColors.border}`,
                      bgcolor: themeColors.controlBg,
                      height: 22,
                      overflow: "hidden",
                    }}
                  >
                    {comparePageButtonItems.map((item, idx) => {
                      if (item === "gap") {
                        return (
                          <Typography
                            key={`gap-${idx}`}
                            sx={{ ...themedTypography.value, width: 16, textAlign: "center", color: themeColors.textMuted, lineHeight: "20px" }}
                          >
                            …
                          </Typography>
                        );
                      }
                      const active = item === activeComparePageIdx;
                      return (
                        <Button
                          key={item}
                          size="small"
                          aria-label={`Show Show4DSTEM multiple group ${item + 1}`}
                          aria-pressed={active}
                          onClick={() => {
                            requestComparePage(item);
                          }}
                          sx={{
                            ...compactButton,
                            minWidth: 23,
                            height: 20,
                            px: 0.4,
                            borderRadius: 0,
                            color: active ? "#fff" : themeColors.textMuted,
                            bgcolor: active ? themeColors.accent : "transparent",
                            "&:hover": { bgcolor: active ? themeColors.accent : themeColors.bgAlt },
                          }}
                        >
                          {item + 1}
                        </Button>
                      );
                    })}
                  </Box>
                  <IconButton
                    size="small"
                    aria-label="Next Show4DSTEM multiple group"
                    disabled={activeComparePageIdx >= activeComparePageCount - 1}
                    onClick={() => {
                      requestComparePage(activeComparePageIdx + 1);
                    }}
                    sx={{ color: activeComparePageIdx >= activeComparePageCount - 1 ? themeColors.textMuted : themeColors.accent, p: 0.2 }}
                  >
                    <FastForwardIcon sx={{ fontSize: 15 }} />
                  </IconButton>
                  </>}
                  <Typography sx={{ ...themedTypography.value, minWidth: compareAllGroups ? 58 : activeComparePageCount > 99 ? 52 : 34, textAlign: "left", flexShrink: 0 }}>{comparePageStatus}</Typography>
                </Box>
              )}
            </Stack>
            {viToolbarControls}
          </Stack>

          {/* VI Canvas */}
          {compareMode && compareDpMode === "all" && <AllDiffractionGrid
            bytes={compareDiffractionBytes} indices={compareDiffractionIndices || []}
            rows={detRows} cols={detCols}
            renderGrid={({engine, slots, ranges}) => <CompareVirtualGrid
              kind="diffraction" bytes={undefined} count={compareDiffractionIndices.length}
              indices={compareDiffractionIndices} gpuSlots={slots} gpuRanges={ranges}
              gpuEngine={engine} labels={frameLabels || []} sourceIds={streamSourceIds} activeIdx={frameIdx}
              shapeRows={detRows} shapeCols={detCols} cols={compareCols || 0}
              colormap={dpColormap} scaleMode={dpScaleMode} vminPct={dpVminPct}
              vmaxPct={dpVmaxPct} percentiles={dpPercentiles} smooth={false}
              absoluteMin={traitDpVmin} absoluteMax={traitDpVmax}
              cursorRow={localKRow} cursorCol={localKCol} status=""
              themeColors={themeColors} panelChromeVisible={panelChromeVisible}
              showScaleBar={showScaleBar} pixelSize={kCalibrated ? kPixelSize : 1}
              pixelUnit={kCalibrated ? kPixelUnit : "px"}
              panelOrder={comparePanelOrder || []} hidden={compareHiddenPanels || []}
              starred={compareStarredPanels || []} reorderMode={compareReorderMode}
              draggingFrame={compareDraggingFrame} pendingMoveFrame={comparePendingMoveFrame}
              maxWidthPx={compareGridWidth} panelGapPx={0}
              preferredPanelWidthPx={dpPanelWidthPx || panelWidthPx}
              onResizeStart={handleCompareGridResizeStart} onSelect={setFrameIdx}
              onToggleStar={toggleCompareStar} onHide={hideCompareFrame}
              onReorderFrame={moveCompareFrame} onDragFrameChange={setCompareDraggingFrame}
              onPendingMoveFrameChange={setComparePendingMoveFrame}
              onPositionChange={roiVirtualDetectorActive ? (row, col, commit) => {
                setLocalKRow(row);
                setLocalKCol(col);
                // All diffraction panels edit the same live virtual detector.
                // Use the primary detector's coalesced preview and finalization paths.
                beginDpRoiInteraction();
                model.set("roi_active", true);
                queueRoiCenter(row, col);
                if (commit) {
                  finishDpRoiInteraction();
                } else {
                  requestCompareViLive();
                }
              } : undefined}
            />}
          />}
          {compareMode ? (
            <CompareVirtualGrid
              residentCountView={residentCountView}
              gpuBytesCurrent={(!offline || dpRoiInteractiveRef.current || dpRoiInteractive || compareRangesDirtyRef.current) && activeViSource === "roi"}
              sourceLoading={qemSeriesLoading}
              scanRegion={compareScanRegion}
              bytes={displayedCompareVirtualImageBytes}
              count={comparePanelCount || 0}
              indices={comparePanelIndices || []}
              gpuSlots={compareGpuSlotsRef.current}
              gpuRanges={compareGpuRangesRef.current}
              gpuVersion={compareGpuVersion}
              gpuEngine={viGpuColormapRef.current}
              labels={frameLabels || []}
              sourceIds={streamSourceIds}
              activeIdx={frameIdx}
              shapeRows={shapeRows}
              shapeCols={shapeCols}
              cols={compareCols || 0}
              colormap={viColormap}
              scaleMode={viScaleMode}
              vminPct={viVminPct}
              vmaxPct={viVmaxPct}
              percentiles={viPercentiles}
              absoluteMin={traitViVmin}
              absoluteMax={traitViVmax}
              smooth={viSmooth}
              cursorRow={localPosRow}
              cursorCol={localPosCol}
              status={compareStatus}
              themeColors={themeColors}
              panelChromeVisible={panelChromeVisible}
              showScaleBar={showScaleBar}
              pixelSize={pixelSize}
              pixelUnit={scanUnit}
              panelOrder={comparePanelOrder || []}
              hidden={compareHiddenPanels || []}
              starred={compareStarredPanels || []}
              reorderMode={compareReorderMode}
              draggingFrame={compareDraggingFrame}
              pendingMoveFrame={comparePendingMoveFrame}
              maxWidthPx={compareGridWidth}
              preferredPanelWidthPx={viPanelWidthPx || panelWidthPx}
              panelGapPx={0}
              onResizeStart={handleCompareGridResizeStart}
              onSelect={selectCompareFrame}
              onToggleStar={toggleCompareStar}
              onHide={hideCompareFrame}
              onReorderFrame={moveCompareFrame}
              onDragFrameChange={setCompareDraggingFrame}
              onPendingMoveFrameChange={setComparePendingMoveFrame}
              onPositionChange={handleComparePositionChange}
              onGpuRendererReady={setCompareGpuRenderer}
            />
          ) : (
            <Box sx={{ ...container.imageBox, width: "100%", maxWidth: regionMapSize ? viCanvasSize : viCanvasWidth, aspectRatio: regionMapSize ? "1 / 1" : `${shapeCols} / ${shapeRows}`, height: "auto", touchAction: "none", ...mobileImageBoxSx }}>
              <canvas
                data-quantem-scientific-output={viGpuVisible ? "show4dstem-virtual-image-cpu" : "show4dstem-virtual-image"}
                ref={virtualCanvasRef}
                width={shapeCols * viFactor}
                height={shapeRows * viFactor}
                style={{
                  position: "absolute",
                  width: "100%",
                  height: "100%",
                  imageRendering: "pixelated",
                  display: "block",
                }}
              />
              <canvas
                data-quantem-scientific-output={viGpuVisible ? "show4dstem-virtual-image" : "show4dstem-virtual-image-gpu"}
                ref={attachVirtualGpuCanvas}
                style={{ position: "absolute", width: "100%", height: "100%",
                  imageRendering: "pixelated", pointerEvents: "none", opacity: viGpuVisible ? 1 : 0 }}
              />
              <LiveScanRegion incomingScan={preview?.scan} onMapSize={setRegionMap} onImageDraw={paintLiveRegion} source={() => ({
                canvas: viOffscreenRef.current, scan: preview?.scan, rows: shapeRows, cols: shapeCols,
                frozen: !!preview?.frozen, region: model.get("live_phase_preview")?.region,
              })} />
              <canvas
                ref={virtualOverlayRef} width={shapeCols} height={shapeRows}
                title="Scroll to zoom. Alt/Option-drag to pan."
                onPointerDown={handleViMouseDown} onPointerMove={handleViMouseMove}
                onPointerUp={handleViMouseUp} onPointerCancel={handleViMouseUp} onMouseLeave={handleViMouseLeave}
                onLostPointerCapture={event => {
                  if (panelPan.vi.release(event)) return;
                  flushScanPosition();
                  flushScanRegion();
                  setIsDraggingVI(false);
                  setIsDraggingViRoi(false);
                  setIsDraggingViRoiResize(false);
                }}
                onWheel={createZoomHandler(setViZoom, setViPanX, setViPanY, viViewRef, virtualOverlayRef, true)}
                onDoubleClick={handleViDoubleClick}
                onTouchStart={handlePanelTouchStart("vi")}
                onTouchMove={handlePanelTouchMove("vi")}
                onTouchEnd={handlePanelTouchEnd}
                onTouchCancel={handlePanelTouchEnd}
                style={{
                  position: "absolute",
                  width: "100%",
                  height: "100%",
                  touchAction: "none",
                  cursor: viPanTool ? (panelPan.vi.active ? "grabbing" : "grab") : (draggingViProfileEndpoint !== null || isDraggingViProfileLine)
                    ? "grabbing"
                    : (viProfileActive && (hoveredViProfileEndpoint !== null || isHoveringViProfileLine))
                      ? "grab"
                      : "crosshair",
                }}
              />
              <canvas ref={viUiRef} width={viCanvasWidth * DPR} height={viCanvasHeight * DPR} style={{ position: "absolute", width: "100%", height: "100%", pointerEvents: "none" }} />
              {showFft && !fftDocked && (
                <FftInset offscreen={fftOffscreenRef} version={fftOffscreenVersion}
                  size={Math.max(72, Math.min(180, Math.round(Math.min(viCanvasWidth, viCanvasHeight) * 0.3)))}
                  panelWidth={viCanvasWidth} panelHeight={viCanvasHeight} box={fftInsetBox} onBoxChange={setFftInsetBox}
                  onDock={() => setFftPlacement("panel")} borderColor={themeColors.border} />
              )}
              {(viPanelLoading || offlineBackendError) && renderPanelLoadingOverlay(
                offlineBackendError === OFFLINE_NEEDS_WEBGPU ? "Needs WebGPU" : offlineBackendError ? "Show4DSTEM load failed" : "Loading virtual image",
              )}
              {liveMissing && (
                <Box data-show4dstem-live-note sx={{ position: "absolute", top: 3, left: 3, bgcolor: "rgba(0,0,0,0.45)", px: 0.5, py: 0.15, pointerEvents: "none" }}>
                  <Typography sx={{ fontSize: 10, color: "rgba(255,255,255,0.85)", whiteSpace: "nowrap", lineHeight: 1.2 }}>
                    no {liveMissing === "Direct" ? "phase" : viSourceLabel(liveMissing)} for this scan
                  </Typography>
                </Box>
              )}
              {panelChromeVisible && cursorInfo && cursorInfo.panel === "VI" && (
                <Box sx={{ position: "absolute", top: 3, right: 3, bgcolor: "rgba(0,0,0,0.35)", px: 0.5, py: 0.15, pointerEvents: "none", minWidth: 100, textAlign: "right" }}>
                  <Typography sx={{ fontSize: 9, fontVariantNumeric: "tabular-nums", color: "rgba(255,255,255,0.7)", whiteSpace: "nowrap", lineHeight: 1.2 }}>
                    ({cursorInfo.row}, {cursorInfo.col}) {formatNumber(cursorInfo.value)}
                  </Typography>
                </Box>
              )}
              {panelChromeVisible && <Box data-show4dstem-resize="vi" aria-label="Resize image panel" onPointerDown={event => handleCanvasResizeStart(event, "vi")} sx={{ position: "absolute", bottom: 0, right: 0, width: 16, height: 16, cursor: "nwse-resize", opacity: 0.6, touchAction: "none", "@media (pointer: coarse)": { opacity: 0.9, "&::before": { content: '""', position: "absolute", inset: -14 } }, background: `linear-gradient(135deg, transparent 50%, ${themeColors.accent} 50%)`, "&:hover": { opacity: 1 } }} />}
            </Box>
          )}

          {/* VI Stats Bar: stats on left, Auto/Smooth toggles on right edge */}
          {showStats && showingPointDose && (
            <Box sx={statsBarSx} aria-label="Point dose">
              <Button size="small" aria-pressed={showCumulativeDose}
                sx={{ ...compactButton, color: showCumulativeDose ? themeColors.accent : themeColors.textMuted }}
                onClick={() => setShowCumulativeDose((show) => !show)}>Cumulate dose</Button>
              {pointExposure && (
                <Typography sx={statsTextSx}>
                  Dose <Box component="span" sx={statsValueSx}>{formatDose(pointExposure.dose)}{showCumulativeDose ? "" : " e⁻/Å²"}</Box>
                </Typography>
              )}
              {showCumulativeDose && pointExposure && (
                <Typography sx={{ ...statsTextSx, whiteSpace: "normal", flexShrink: 1 }}
                  title={`${pointExposure.frames} completed exposures`}>
                  Cumulative <Box component="span" sx={statsValueSx}>{formatDose(pointExposure.total)} e⁻/Å²</Box>
                  {" · "}({pointExposure.row},{"\u00a0"}{pointExposure.col})
                </Typography>
              )}
            </Box>
          )}
          {showSettledStats && !showingPointDose && !viPanelLoading && <Subscribe store={viDisplayStore}>{({ stats: viStats }) => hasImageStats(viStats) && (
            <Box sx={statsBarSx}>
              {dose != null && Number.isFinite(dose) && <Typography sx={statsTextSx}
                title={`Electron dose ${Math.round(dose).toLocaleString("en-US")} e⁻/Å²: mean counts per scan position ÷ (counts per electron × scan step area)`}>Dose <Box component="span" sx={statsValueSx}>{formatDose(dose)} e⁻/Å²</Box></Typography>}
              <Typography sx={statsTextSx} title={`Mean ${viStats[0]}`}>Mean <Box component="span" sx={statsValueSx}>{formatMean(viStats[0], viStats[3])}</Box></Typography>
              <Typography sx={statsTextSx}>Min <Box component="span" sx={statsValueSx}>{formatStat(viStats[1])}</Box></Typography>
              <Typography sx={statsTextSx}>Max <Box component="span" sx={statsValueSx}>{formatStat(viStats[2])}</Box></Typography>
              <Typography sx={statsTextSx}>Std <Box component="span" sx={statsValueSx}>{formatStat(viStats[3])}</Box></Typography>
            </Box>
          )}</Subscribe>}

          {/* VI Profile sparkline */}
          {!compareMode && viProfileActive && (
            <Box sx={{ mt: `${SPACING.XS}px`, width: "100%", maxWidth: viCanvasWidth, boxSizing: "border-box", ...mobileImageBoxSx }}>
              <canvas
                ref={viProfileCanvasRef}
                onMouseMove={handleViProfileMouseMove}
                onMouseLeave={handleViProfileMouseLeave}
                style={{ width: "100%", height: viProfileHeight, display: "block", border: `1px solid ${themeColors.border}`, borderBottom: "none", cursor: "crosshair" }}
              />
              <Box
                onPointerDown={(event) => {
                  event.preventDefault();
                  setIsResizingViProfile(true);
                  viProfileResizeStart.current = { startY: event.clientY, startHeight: viProfileHeight };
                }}
                sx={{ width: "100%", height: 4, cursor: "ns-resize", position: "relative", touchAction: "none", "@media (pointer: coarse)": { "&::before": { content: '""', position: "absolute", left: 0, right: 0, top: -20, bottom: -20 } }, borderTop: `1px solid ${themeColors.border}`, borderLeft: `1px solid ${themeColors.border}`, borderRight: `1px solid ${themeColors.border}`, borderBottom: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg, "&:hover": { bgcolor: themeColors.accent } }}
              />
            </Box>
          )}

          {/* VI Controls - Two rows with histogram on right */}
          {controlsVisible && (
            <>
              <Button
                size="small"
                onClick={() => setMobileViOptionsOpen(open => !open)}
                sx={mobileOptionToggleSx}
                endIcon={mobileViOptionsOpen ? <KeyboardArrowUpIcon fontSize="small" /> : <KeyboardArrowDownIcon fontSize="small" />}
              >
                <Box component="span">Image options</Box>
                <Box component="span" sx={mobileOptionSummarySx}>{viOptionSummary}</Box>
              </Button>
              <Box sx={mobileOptionsPanelSx(mobileViOptionsOpen)}>
                <Box sx={mobileOptionsContentSx}>
                  {/* Left: Two rows of controls */}
                  {viControlRows}
                  {/* Right: Histogram spanning both rows */}
                  <Box sx={histogramBesideSx}>
                    {contrastRangeMenu("Image", contrastRangeChoice(viPercentiles, viVminPct, viVmaxPct), chooseViContrastRange)}
                    <Subscribe store={viDisplayStore}>{(vi) => (
                    <Histogram data={vi.histogramData} bins={vi.histogramBins} vminPct={viVminPct} vmaxPct={viVmaxPct} onRangeChange={moveViContrastHandles} width={110} height={40} sliderInset={6} theme={themeInfo.theme} dataMin={vi.dataMin} dataMax={vi.dataMax}
                      fixedRange={traitViVmin != null && traitViVmax != null ? [traitViVmin, traitViVmax] : undefined} />)}
                    </Subscribe>
                  </Box>
                </Box>
              </Box>
              {!embedded && scanChoiceRows}
              {showDirectCalibrationPanel && (
                <Box sx={{ mt: `${SPACING.XS}px`, width: "100%", maxWidth: viCanvasWidth, boxSizing: "border-box", ...mobileImageBoxSx }}>
                  <Button
                    size="small"
                    onClick={() => setDirectCalOpen(!directCalOpen)}
                    sx={directCalToggleSx}
                    endIcon={directCalOpen ? <KeyboardArrowUpIcon fontSize="small" /> : <KeyboardArrowDownIcon fontSize="small" />}
                    aria-expanded={directCalOpen}
                  >
                    <Box component="span">Direct ptycho calibration</Box>
                    <Box component="span" sx={mobileOptionSummarySx}>{directCalSummary}</Box>
                  </Button>
                  {directCalOpen && (
                  <Box
                    sx={{
                      border: `1px solid ${themeColors.border}`,
                      borderTop: "none",
                      bgcolor: themeColors.controlBg,
                      px: 1,
                      py: 0.75,
                      display: "flex",
                      flexDirection: "column",
                      gap: `${SPACING.XS}px`,
                      boxSizing: "border-box",
                    }}
                  >
                  <Stack direction="row" alignItems="center" sx={{ gap: 0.75, flexWrap: "wrap" }}>
                    {directProgressText && (
                      <Typography
                        role="status"
                        sx={{
                          ...themedTypography.label,
                          color: directStatusIsFailure
                            ? "#d32f2f"
                            : directBusy
                              ? themeColors.accent
                              : themeColors.textMuted,
                          minWidth: 0,
                          flex: "1 1 120px",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={directProgressText}
                      >
                        {directProgressText}
                      </Typography>
                    )}
                    {hasDirectCalibrationDownload && (
                      <Button
                        size="small"
                        onClick={downloadDirectCalibration}
                        disabled={directBusy}
                        sx={{ ...compactButton, color: themeColors.accent, ml: "auto" }}
                      >
                        Download JSON
                      </Button>
                    )}
                  </Stack>
                  <Box
                    sx={{
                      display: "grid",
                      gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                      gap: "4px 12px",
                      "@media (max-width: 700px)": {
                        gridTemplateColumns: "1fr",
                      },
                    }}
                  >
                    {([
                      {
                        key: "c10",
                        label: "C10",
                        unit: "nm",
                        value: Number(directC10Nm ?? 0),
                        min: -directC10Limit,
                        max: directC10Limit,
                        step: 1,
                        precision: 0,
                        setValue: setDirectC10Nm,
                        schedule: (value: number) => scheduleDirectTuneCommit({ c10Nm: value }),
                        commit: (value: number) => commitDirectTuneNow({ c10Nm: value }),
                        title: "Defocus in nanometers. Release the slider to reconstruct.",
                      },
                      {
                        key: "c12",
                        label: "C12",
                        unit: "nm",
                        value: Number(directC12Nm ?? 0),
                        min: 0,
                        max: directC12Limit,
                        step: 1,
                        precision: 0,
                        setValue: setDirectC12Nm,
                        schedule: (value: number) => scheduleDirectTuneCommit({ c12Nm: value }),
                        commit: (value: number) => commitDirectTuneNow({ c12Nm: value }),
                        title: "Two-fold astigmatism magnitude in nanometers. Release the slider to reconstruct.",
                      },
                      {
                        key: "phi12",
                        label: "φ12",
                        unit: "°",
                        value: Number(directPhi12Deg ?? 0),
                        min: -180,
                        max: 180,
                        step: 1,
                        precision: 0,
                        setValue: setDirectPhi12Deg,
                        schedule: (value: number) => scheduleDirectTuneCommit({ phi12Deg: value }),
                        commit: (value: number) => commitDirectTuneNow({ phi12Deg: value }),
                        title: "Two-fold astigmatism angle. Release the slider to reconstruct.",
                      },
                      {
                        key: "rotation",
                        label: "Rotation",
                        unit: "°",
                        value: Number(directRotationDeg ?? 0),
                        // the physical scan-to-detector rotation: the whole turn, the 180-degree reversal included
                        min: 0,
                        max: 360,
                        step: 0.1,
                        precision: 1,
                        setValue: setDirectRotationDeg,
                        schedule: (value: number) => scheduleDirectTuneCommit({ rotationDeg: value }),
                        commit: (value: number) => commitDirectTuneNow({ rotationDeg: value }),
                        title: "Scan-detector rotation angle. Release the slider to reconstruct.",
                      },
                    ] as const).map((control) => (
                      <Box key={control.key} sx={{ minWidth: 0 }}>
                        <Tooltip title={control.title} placement="top" arrow>
                          <Typography sx={{ ...themedTypography.label, color: themeColors.textMuted, cursor: "help", mb: -0.5 }}>
                            {control.label} <Box component="span" sx={{ color: themeColors.accent }}>{control.value.toFixed(control.precision)}</Box> {control.unit}
                          </Typography>
                        </Tooltip>
                        <Slider
                          value={control.value}
                          min={control.min}
                          max={control.max}
                          step={control.step}
                          disabled={directBusy}
                          onChange={(_, value) => {
                            const next = Number(Array.isArray(value) ? value[0] : value);
                            control.setValue(next);
                            control.schedule(next);
                          }}
                          onChangeCommitted={(_, value) => control.commit(Number(Array.isArray(value) ? value[0] : value))}
                          size="small"
                          valueLabelDisplay="auto"
                          valueLabelFormat={(value) => `${Number(value).toFixed(control.precision)} ${control.unit}`}
                          sx={directTuneSliderSx}
                        />
                      </Box>
                    ))}
                  </Box>
                  </Box>
                  )}
                </Box>
              )}
            </>
          )}
        </Box>

        {/* THIRD COLUMN: FFT Panel (conditionally shown) */}
        {fftDocked && (
          <Box sx={{ width: viPanelWidth, maxWidth: "100%", ...mobilePanelSx }}>
            {/* FFT Header */}
            <Stack direction="row" justifyContent="space-between" alignItems="center" sx={panelHeaderSx}>
              <Typography variant="caption" sx={{ ...themedTypography.label, color: roiFftActive && fftCropDims ? accentGreen : themeColors.textMuted }}>{roiFftActive && fftCropDims ? `ROI FFT (${fftCropDims.cropWidth}\u00D7${fftCropDims.cropHeight})` : "FFT"}</Typography>
              {controlsVisible && <Stack direction="row" spacing={`${SPACING.SM}px`} alignItems="center">
                <Button size="small" sx={compactButton} onClick={() => setFftPlacement("inset")}>Inset</Button>
                <Button size="small" sx={compactButton} disabled={fftZoom === 1 && fftPanX === 0 && fftPanY === 0} onClick={() => { setFftZoom(1); setFftPanX(0); setFftPanY(0); }}>Reset</Button>
              </Stack>}
            </Stack>

            {/* FFT Canvas */}
            <Box sx={{ ...container.imageBox, width: "100%", maxWidth: viCanvasWidth, aspectRatio: `${shapeCols} / ${shapeRows}`, height: "auto", touchAction: "none", ...mobileImageBoxSx }}>
              <canvas data-quantem-scientific-output="show4dstem-fft"
                title={fftSpectrumRef.current?.hasGaps ? "Unmeasured pixels are zero for the FFT." : undefined}
                ref={fftCanvasRef} width={fftRenderWidth} height={fftRenderHeight} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", imageRendering: "pixelated", opacity: fftGpuActive ? 0 : 1 }} />
              <canvas
                ref={attachFftGpuCanvas}
                data-quantem-fft-webgpu={fftGpuActive ? "true" : "false"}
                width={fftRenderWidth}
                height={fftRenderHeight}
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", imageRendering: "pixelated", pointerEvents: "none", opacity: fftGpuActive ? 1 : 0 }}
                aria-hidden="true"
              />
              <canvas
                ref={fftOverlayRef} width={fftRenderWidth} height={fftRenderHeight}
                onMouseDown={handleFftMouseDown} onMouseMove={handleFftMouseMove}
                onMouseUp={handleFftMouseUp} onMouseLeave={handleFftMouseLeave}
                onWheel={createZoomHandler(setFftZoom, setFftPanX, setFftPanY, fftViewRef, fftOverlayRef)}
                onDoubleClick={handleFftDoubleClick}
                onTouchStart={handlePanelTouchStart("fft")}
                onTouchMove={handlePanelTouchMove("fft")}
                onTouchEnd={handlePanelTouchEnd}
                onTouchCancel={handlePanelTouchEnd}
                style={{ position: "absolute", width: "100%", height: "100%", touchAction: "none", cursor: isDraggingFFT ? "grabbing" : "grab" }}
              />
              {fftPanelLoading && renderPanelLoadingOverlay("Loading FFT")}
              {panelChromeVisible && <Box data-show4dstem-resize="vi" aria-label="Resize image panel" onPointerDown={event => handleCanvasResizeStart(event, "vi")} sx={{ position: "absolute", bottom: 0, right: 0, width: 16, height: 16, cursor: "nwse-resize", opacity: 0.6, touchAction: "none", "@media (pointer: coarse)": { opacity: 0.9, "&::before": { content: '""', position: "absolute", inset: -14 } }, background: `linear-gradient(135deg, transparent 50%, ${themeColors.accent} 50%)`, "&:hover": { opacity: 1 } }} />}
            </Box>

            {/* FFT Stats Bar */}
            {showSettledStats && !fftPanelLoading && hasImageStats(fftStats) && (
              <Box sx={statsBarSx}>
                <Typography sx={statsTextSx}>Mean <Box component="span" sx={statsValueSx}>{formatStat(fftStats[0])}</Box></Typography>
                <Typography sx={statsTextSx}>Min <Box component="span" sx={statsValueSx}>{formatStat(fftStats[1])}</Box></Typography>
                <Typography sx={statsTextSx}>Max <Box component="span" sx={statsValueSx}>{formatStat(fftStats[2])}</Box></Typography>
                <Typography sx={statsTextSx}>Std <Box component="span" sx={statsValueSx}>{formatStat(fftStats[3])}</Box></Typography>
              </Box>
            )}

            {/* FFT D-spacing readout */}
            {fftClickInfo && (
              <Box sx={{ mt: `${SPACING.XS}px`, px: 1, py: 0.5, bgcolor: themeColors.bgAlt, display: "flex", gap: 2, alignItems: "center", flexWrap: "wrap", maxWidth: "100%", boxSizing: "border-box" }}>
                <Typography sx={{ fontSize: 11, color: themeColors.textMuted }}>
                  Spot <Box component="span" sx={{ color: themeColors.accent }}>({fftClickInfo.row.toFixed(1)}, {fftClickInfo.col.toFixed(1)})</Box>
                </Typography>
                <Typography sx={{ fontSize: 11, color: themeColors.textMuted }}>
                  dist <Box component="span" sx={{ color: themeColors.accent }}>{fftClickInfo.distPx.toFixed(1)} px</Box>
                </Typography>
                {fftClickInfo.dSpacing != null && (
                  <Typography sx={{ fontSize: 11, fontWeight: "bold", color: themeColors.accent }}>
                    d = {formatDSpacing(fftClickInfo.dSpacing, scanUnit)}
                  </Typography>
                )}
                {fftClickInfo.spatialFreq != null && (
                  <Typography sx={{ fontSize: 11, color: themeColors.textMuted }}>
                    q = <Box component="span" sx={{ color: themeColors.accent }}>{formatSpatialFrequency(fftClickInfo.spatialFreq, scanUnit)}</Box>
                  </Typography>
                )}
              </Box>
            )}

            {/* FFT Controls - Two rows with histogram on right */}
            {controlsVisible && (
              <>
                <Button
                  size="small"
                  onClick={() => setMobileFftOptionsOpen(open => !open)}
                  sx={mobileOptionToggleSx}
                  endIcon={mobileFftOptionsOpen ? <KeyboardArrowUpIcon fontSize="small" /> : <KeyboardArrowDownIcon fontSize="small" />}
                >
                  <Box component="span">FFT options</Box>
                  <Box component="span" sx={mobileOptionSummarySx}>{fftOptionSummary}</Box>
                </Button>
                <Box sx={mobileOptionsPanelSx(mobileFftOptionsOpen)}>
                  <Box sx={mobileOptionsContentSx}>
                    {/* Left: Two rows of controls */}
                    <Box sx={{ display: "flex", flexDirection: "column", gap: `${SPACING.XS}px`, flex: "1 1 220px", minWidth: 0, justifyContent: "center" }}>
                      {/* Row 1: Scale + Clip */}
                      <Box sx={{ ...controlRow, border: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg }}>
                        <ScaleToggle value={fftScaleMode} onChange={setFftScaleMode} name="FFT" />
                        <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Auto</Typography>
                        <Switch checked={fftAuto} onChange={(event) => toggleFftAuto(event.target.checked)} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "FFT auto contrast" } }} />
                        {fftCropDims && (
                          <>
                            <Typography sx={{ ...themedTypography.label, fontSize: 10 }}>Win</Typography>
                            <Switch checked={fftWindow} onChange={(event) => setFftWindow(event.target.checked)} size="small" sx={switchStyles.small} slotProps={{ input: { "aria-label": "FFT window" } }} />
                          </>
                        )}
                      </Box>
                      {/* Row 2: Color */}
                      <Box sx={{ ...controlRow, border: `1px solid ${themeColors.border}`, bgcolor: themeColors.controlBg }}>
                        <Select title="Colormap" inputProps={{ "aria-label": "Colormap" }} value={fftColormap} onChange={(event) => setFftColormap(String(event.target.value))} size="small" sx={{ ...themedSelect, minWidth: 65, fontSize: 10 }} MenuProps={themedMenuProps}>
                          {COLORMAP_OPTIONS}
                        </Select>
                      </Box>
                    </Box>
                    {/* Right: Histogram spanning both rows */}
                    <Box sx={{ display: "flex", flexDirection: "column", alignItems: "flex-start", justifyContent: "center", flex: "0 0 auto", maxWidth: "100%" }}>
                      {(fftHistogramData || fftHistogramBins) && (
                        <Histogram data={fftHistogramData} bins={fftHistogramBins} vminPct={fftVminPct} vmaxPct={fftVmaxPct} onRangeChange={(min, max) => { setFftVminPct(min); setFftVmaxPct(max); }} width={110} height={40} sliderInset={6} theme={themeInfo.theme} dataMin={fftDataMin} dataMax={fftDataMax} />
                      )}
                    </Box>
                  </Box>
                </Box>
              </>
            )}
          </Box>
        )}
      </Stack>

    </Box>
  );
}

export default { render: createRender(Show4DSTEM) };
