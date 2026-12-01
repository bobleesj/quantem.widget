/// <reference types="@webgpu/types" />
/**
 * Show3DVolume - Interactive WebGPU 3D volume studio.
 *
 * Renders single (slices, rows, cols), multi-panel (panel, slices, rows, cols),
 * or paged (page, panel, slices, rows, cols) volumes with 100% camera-locked
 * multi-panel orbit/zoom/pan, Alpha / MIP / Shaded Isosurface raymarching,
 * transfer function (threshold floor, opacity, gamma, contrast histogram),
 * 3D clip box (Z / Row / Col), turntable orbit, 3D point markers, client-side
 * 3D DoG atom/peak detection, and PNG / GIF / MP4 / standalone HTML export.
 */
import * as React from "react";
import { createRender, useModel, useModelState } from "@anywidget/react";
import Box from "@mui/material/Box";
import Typography from "@mui/material/Typography";
import Slider, { LiveNumberSlider } from "../shared/Slider";
import Select from "@mui/material/Select";
import Menu from "@mui/material/Menu";
import MenuItem from "@mui/material/MenuItem";
import Popover from "@mui/material/Popover";
import Switch from "@mui/material/Switch";
import ToggleButton from "@mui/material/ToggleButton";
import ToggleButtonGroup from "@mui/material/ToggleButtonGroup";
import Button from "@mui/material/Button";
import IconButton from "@mui/material/IconButton";
import Stack from "@mui/material/Stack";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PauseIcon from "@mui/icons-material/Pause";
import FastRewindIcon from "@mui/icons-material/FastRewind";
import StopIcon from "@mui/icons-material/Stop";
import { sliderStyles, SPACING, switchStyles, upwardMenuProps } from "../controlStyles";
import { useTheme, WIDGET_UI_FONT } from "../theme";
import {
  CameraState,
  DEFAULT_CAMERA,
  VolumeRenderer,
  type VolumeRenderMode,
  type VolumeRenderParams,
  computePhysicalAspect,
} from "../show3dslices/webgpu-volume";
import {
  applyStandaloneWidgetViewState,
  downloadBlob,
  extractBytes,
  extractVolumeArray,
  formatNumber,
  preserveRestoredWidgetModelsOnSave,
  standaloneHtmlWithCurrentWidgetState,
  standaloneWidgetStaticHtmlFromDocument,
  type VolumeArray,
} from "../format";
import { COLORMAPS, COLORMAP_NAMES } from "../display/colormaps";
import { findDataRange, percentileHistogram, percentileWindow, signedLog1p } from "../display/stats";
import { dequantizeUint8 } from "../display/quantization";
import { encodeIndexedGif, quantizeRgbaForBrowserGif } from "../show3d/gif";
import { MetadataSection } from "../widgetInfo";
import { InfoTooltip } from "../shared/InfoTooltip";
import { RenderPathBadge } from "../shared/RenderPathBadge";
import { remountOnGPULoss } from "../shared/gpuLossRemount";
import { KeyboardShortcuts } from "../shared/KeyboardShortcuts";
import { exportTitleSlug, formatEstimatedHtmlSize, formatSavedBytes } from "../shared/exportFormat";
import { HTML_PICKER_TYPE, type PendingSave, pickSaveHandle, useSaveExportPayload } from "../shared/exportSave";
import { Histogram } from "../shared/Histogram";
import { shouldIgnoreWidgetShortcut } from "../shared/widgetShortcuts";
import {
  type AtomDetectMode,
  type AtomDetectPolarity,
  type VolumeMarker,
  detectAtoms3D,
  estimateAutoVacuumFloor,
} from "./atomDetect";
import {
  type CompositePanelCapture,
  type OverlayDrawOptions,
  type ProjectedMarker,
  drawVolumeOverlay,
  renderCompositeExportCanvas,
} from "./overlay";
import { computeVolumeDiff, type VolumeDiffMode } from "./diff";

const VOLUME_VIEW_PRESETS = [
  { value: "tilted" as const, label: "Tilt", description: "tilted view, slab tipped toward you" },
  { value: "top" as const, label: "Top", description: "top (XY) view" },
  { value: "side" as const, label: "Side", description: "side vertical plane view" },
] as const;

const compactButton = {
  borderRadius: 0,
  fontSize: 10,
  textTransform: "none" as const,
  letterSpacing: 0,
  whiteSpace: "nowrap" as const,
  py: 0.25,
  px: 1,
  minWidth: 0,
  "&.Mui-disabled": { color: "#666", borderColor: "#444" },
};

const planeToggleButtonSx = {
  minWidth: 32,
  height: 18,
  px: 0.7,
  py: 0.1,
  fontSize: 10,
  lineHeight: 1,
  borderRadius: 0,
  color: "primary.main",
  borderColor: "divider",
  textTransform: "none",
  letterSpacing: 0,
  "&.Mui-selected": {
    color: "primary.contrastText",
    bgcolor: "primary.main",
    "&:hover": { bgcolor: "primary.dark" },
  },
  "&:hover": { bgcolor: "action.hover" },
} as const;

const controlRow = {
  display: "flex",
  alignItems: "center",
  gap: `${SPACING.SM}px`,
  px: 1,
  py: 0.5,
  width: "fit-content",
  whiteSpace: "nowrap" as const,
};

const controlPanel = {
  select: {
    minWidth: 96,
    flexShrink: 0,
    fontSize: 11,
    "& .MuiSelect-select": { py: 0.5, textOverflow: "clip", overflow: "visible" },
  },
};

type VolumeView = "tilted" | "top" | "side";
const VIEWPORT_BG_CSS = "#0b0d12";
const VIEWPORT_BG_RGB: [number, number, number] = [11 / 255, 13 / 255, 18 / 255];

const VOLUME_VIEW_CAMERAS: Record<VolumeView, Pick<CameraState, "yaw" | "pitch" | "roll">> = {
  tilted: { yaw: 0.56, pitch: 0.62, roll: 0 },
  top: { yaw: Math.PI, pitch: 0, roll: Math.PI },
  side: { yaw: 0, pitch: Math.PI * 0.49, roll: 0 },
};

const viewCamera = (view: string): CameraState => ({
  ...DEFAULT_CAMERA,
  distance: 1.45,
  ...(VOLUME_VIEW_CAMERAS[view as VolumeView] ?? VOLUME_VIEW_CAMERAS.tilted),
});

const RENDER_MODES: readonly { value: VolumeRenderMode; label: string; tip: string }[] = [
  { value: "alpha", label: "Alpha", tip: "Emission-absorption alpha raymarching" },
  { value: "mip", label: "MIP", tip: "Maximum Intensity Projection" },
  { value: "isosurface", label: "Iso", tip: "Gradient-shaded 3D isosurface" },
];

const TURNTABLE_SPEEDS = [0.5, 1, 2] as const;
const DIFF_COLORMAPS = ["RdBu_r", "RdBu", "seismic"] as const;

const SHOW3DVOLUME_STANDALONE_KEYS = [
  "title", "show_title", "page_idx", "page_labels", "active_panel", "panel_titles",
  "cmap", "log_scale", "flip", "auto_contrast", "vmin", "vmax", "image_vmin_pct",
  "image_vmax_pct", "render_mode", "threshold_floor", "volume_opacity", "gamma",
  "iso_level", "orthographic", "show_colorbar", "show_axes", "show_clip_box",
  "show_controls", "controls_collapsed", "clip_z", "clip_row", "clip_col",
  "voxel_size_A", "slice_stretch", "view", "size", "panel_width_px", "view_state",
  "turntable", "turntable_speed", "markers", "show_markers", "marker_size", "dim_labels",
  "show_diff", "diff_mode", "diff_cmap", "diff_panels",
] as const;

function switchInputSlot(ariaLabel: string) {
  return { input: { role: "switch", "aria-label": ariaLabel } };
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function extractVolume(
  dataView: DataView | ArrayBuffer | Uint8Array,
  dtype: string,
  offline: boolean,
  offlineMin: number,
  offlineMax: number,
  numCols: number,
  numRows: number,
  numSlices: number,
  panelCount = 1,
): VolumeArray | null {
  const panels = Math.max(1, Math.floor(panelCount || 1));
  const count = Math.max(0, Math.floor(numCols) * Math.floor(numRows) * Math.floor(numSlices) * panels);
  if (count === 0) return null;
  if (!offline) return extractVolumeArray(dataView, dtype, count);
  const bytes = extractBytes(dataView);
  if (bytes.length === 0) return null;
  const usable = Math.min(count, bytes.length);
  const lo = Number.isFinite(offlineMin) ? offlineMin : 0;
  const hi = Number.isFinite(offlineMax) ? offlineMax : lo;
  const out = new Float32Array(count);
  dequantizeUint8(bytes.subarray(0, usable), lo, hi, out);
  if (usable < count) out.fill(lo, usable);
  return out;
}

function formatPhysicalLength(voxels: number, spacingA: number): string {
  if (!(spacingA > 0)) return `${voxels} px`;
  const totalA = voxels * spacingA;
  if (totalA >= 100) return `${formatNumber(totalA / 10, 2)} nm`;
  return `${formatNumber(totalA, 2)} Å`;
}

function pickSupportedVideoMime(): string | null {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return null;
  }
  const candidates = [
    "video/mp4;codecs=avc1.42E01E",
    "video/mp4",
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
  ];
  for (const mime of candidates) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    } catch {
      // Ignore probe error
    }
  }
  return null;
}

interface LiveParamsState {
  thresholdFloor: number;
  opacity: number;
  gamma: number;
  isoLevel: number;
  clipMin: [number, number, number];
  clipMax: [number, number, number];
  sliceStretch: number;
  vminPct: number;
  vmaxPct: number;
}

function Show3DVolume() {
  const model = useModel();
  React.useLayoutEffect(() => applyStandaloneWidgetViewState(model), [model]);
  React.useEffect(() => preserveRestoredWidgetModelsOnSave(model), [model]);

  const [exportLight] = useModelState<boolean>("_export_light");
  const { themeInfo, colors: themeColors } = useTheme(exportLight);

  // Volume geometry & data traits
  const [volumeBytes] = useModelState<DataView>("volume_bytes");
  const [volumeShape] = useModelState<number[]>("volume_shape");
  const [volumeDtype] = useModelState<string>("volume_dtype");
  const [offline] = useModelState<boolean>("offline");
  const [offlineMin] = useModelState<number>("_offline_min");
  const [offlineMax] = useModelState<number>("_offline_max");

  const [panelCount] = useModelState<number>("panel_count");
  const [activePanel, setActivePanel] = useModelState<number>("active_panel");
  const [panelTitles] = useModelState<string[]>("panel_titles");
  const [nPages] = useModelState<number>("n_pages");
  const [pageIdx, setPageIdx] = useModelState<number>("page_idx");
  const [panelsPerPage] = useModelState<number>("panels_per_page");
  const [pageLabels] = useModelState<string[]>("page_labels");

  // Header & metadata traits
  const [title] = useModelState<string>("title");
  const [showTitle] = useModelState<boolean>("show_title");
  const [voxelSizeA] = useModelState<number[]>("voxel_size_A");
  const [dimLabels] = useModelState<string[]>("dim_labels");
  const [panelWidthPx] = useModelState<number>("panel_width_px");
  const [showControls] = useModelState<boolean>("show_controls");
  const [controlsCollapsed, setControlsCollapsed] = useModelState<boolean>("controls_collapsed");

  // Transfer function & rendering traits
  const [cmap, setCmap] = useModelState<string>("cmap");
  const [logScale, setLogScale] = useModelState<boolean>("log_scale");
  const [flip, setFlip] = useModelState<boolean>("flip");
  const [autoContrast, setAutoContrast] = useModelState<boolean>("auto_contrast");
  const [traitVmin, setTraitVmin] = useModelState<number | null>("vmin");
  const [traitVmax, setTraitVmax] = useModelState<number | null>("vmax");
  const [imageVminPct, setImageVminPct] = useModelState<number>("image_vmin_pct");
  const [imageVmaxPct, setImageVmaxPct] = useModelState<number>("image_vmax_pct");

  const [renderMode, setRenderMode] = useModelState<VolumeRenderMode>("render_mode");
  const [thresholdFloor, setThresholdFloor] = useModelState<number>("threshold_floor");
  const [volumeOpacity, setVolumeOpacity] = useModelState<number>("volume_opacity");
  const [gamma, setGamma] = useModelState<number>("gamma");
  const [isoLevel, setIsoLevel] = useModelState<number>("iso_level");
  const [orthographic, setOrthographic] = useModelState<boolean>("orthographic");
  const [showColorbar, setShowColorbar] = useModelState<boolean>("show_colorbar");
  const [showAxes, setShowAxes] = useModelState<boolean>("show_axes");
  const [showClipBox, setShowClipBox] = useModelState<boolean>("show_clip_box");
  const [sliceStretch, setSliceStretch] = useModelState<number>("slice_stretch");

  // Clip box traits
  const [clipZ, setClipZ] = useModelState<number[]>("clip_z");
  const [clipRow, setClipRow] = useModelState<number[]>("clip_row");
  const [clipCol, setClipCol] = useModelState<number[]>("clip_col");

  // Camera & turntable traits
  const [view, setView] = useModelState<string>("view");
  const [viewState, setViewState] = useModelState<Record<string, unknown>>("view_state");
  const [turntable, setTurntable] = useModelState<boolean>("turntable");
  const [turntableSpeed, setTurntableSpeed] = useModelState<number>("turntable_speed");

  // 3D markers traits
  const [markers, setMarkers] = useModelState<VolumeMarker[]>("markers");
  const [showMarkers, setShowMarkers] = useModelState<boolean>("show_markers");
  const [markerSize] = useModelState<number>("marker_size");

  // 3D diff comparison traits
  const [showDiff, setShowDiff] = useModelState<boolean>("show_diff");
  const [diffMode, setDiffMode] = useModelState<VolumeDiffMode>("diff_mode");
  const [diffCmap, setDiffCmap] = useModelState<string>("diff_cmap");
  const [diffPanels, setDiffPanels] = useModelState<number[]>("diff_panels");

  // Export handshake traits
  const [exportEnabled] = useModelState<boolean>("export_enabled");
  const [, setExportRequest] = useModelState<string>("export_request");
  const [exportStatus] = useModelState<string>("export_status");
  const [exportPayload] = useModelState<DataView>("export_payload");
  const [exportPayloadId] = useModelState<string>("export_payload_id");
  const [exportPayloadFilename] = useModelState<string>("export_payload_filename");

  // Unpack volume arrays
  const numSlices = Math.max(1, volumeShape?.[0] ?? 1);
  const numRows = Math.max(1, volumeShape?.[1] ?? 1);
  const numCols = Math.max(1, volumeShape?.[2] ?? 1);
  const safePanelCount = Math.max(1, panelCount || 1);
  const safeNPages = Math.max(1, nPages || 1);
  const safePageIdx = clamp(pageIdx || 0, 0, safeNPages - 1);
  const isPaged = safeNPages > 1 && panelsPerPage > 0;

  const visiblePanelIndices = React.useMemo(() => {
    if (isPaged) {
      const start = safePageIdx * panelsPerPage;
      const count = Math.min(panelsPerPage, Math.max(0, safePanelCount - start));
      return Array.from({ length: count }, (_, idx) => start + idx);
    }
    return Array.from({ length: safePanelCount }, (_, idx) => idx);
  }, [isPaged, safePageIdx, panelsPerPage, safePanelCount]);

  const rawVolumeAll = React.useMemo(
    () => extractVolume(
      volumeBytes,
      volumeDtype || "float32",
      Boolean(offline),
      offlineMin ?? 0,
      offlineMax ?? 1,
      numCols,
      numRows,
      numSlices,
      safePanelCount,
    ),
    [volumeBytes, volumeDtype, offline, offlineMin, offlineMax, numCols, numRows, numSlices, safePanelCount],
  );

  const panelStride = numSlices * numRows * numCols;
  const panelVolumes = React.useMemo(() => {
    if (!rawVolumeAll) return [] as VolumeArray[];
    return Array.from({ length: safePanelCount }, (_, p) => rawVolumeAll.subarray(p * panelStride, (p + 1) * panelStride));
  }, [rawVolumeAll, safePanelCount, panelStride]);

  const canDiff = visiblePanelIndices.length >= 2 && panelVolumes.length >= 2;
  const [diffIdxA, diffIdxB] = React.useMemo<[number, number]>(() => {
    if (visiblePanelIndices.length < 2) return [0, 0];
    const visSet = new Set(visiblePanelIndices);
    const rawA = Array.isArray(diffPanels) ? diffPanels[0] : undefined;
    const rawB = Array.isArray(diffPanels) ? diffPanels[1] : undefined;
    const a = typeof rawA === "number" && visSet.has(rawA) ? rawA : visiblePanelIndices[0];
    let b = typeof rawB === "number" && visSet.has(rawB) ? rawB : visiblePanelIndices[1];
    if (b === a) {
      b = visiblePanelIndices.find((idx) => idx !== a) ?? visiblePanelIndices[1];
    }
    return [a, b];
  }, [visiblePanelIndices, diffPanels]);

  const resolvedDiffMode: VolumeDiffMode = diffMode === "abs" ? "abs" : "signed";
  const diffActive = canDiff && Boolean(showDiff);
  const effectiveDiffCmap = resolvedDiffMode === "signed"
    ? (COLORMAPS[diffCmap] ? diffCmap : "RdBu_r")
    : (COLORMAPS[cmap] ? cmap : "plasma");

  const diffResult = React.useMemo(() => {
    if (!diffActive) return null;
    return computeVolumeDiff(panelVolumes[diffIdxA], panelVolumes[diffIdxB], resolvedDiffMode);
  }, [diffActive, panelVolumes, diffIdxA, diffIdxB, resolvedDiffMode]);

  const activePanelVol = panelVolumes[clamp(activePanel, 0, Math.max(0, panelVolumes.length - 1))] ?? panelVolumes[0] ?? null;

  // Global stats across visible panels (active panel used for histogram preview to keep 60fps light)
  const dataStats = React.useMemo(() => {
    if (!activePanelVol || activePanelVol.length === 0) {
      return {
        min: 0, max: 1, p005: 0, p2: 0, p50: 0, p98: 1, p995: 1,
        logMin: 0, logMax: 1, logP005: 0, logP2: 0, logP50: 0, logP98: 1, logP995: 1,
        sampleF32: new Float32Array(0),
      };
    }
    // Downsample up to 65k voxels for histogram & global min/max (fast even for 256^3)
    const step = Math.max(1, Math.floor(activePanelVol.length / 65536));
    const sampleLen = Math.ceil(activePanelVol.length / step);
    const sample = new Float32Array(sampleLen);
    for (let i = 0, j = 0; i < activePanelVol.length && j < sampleLen; i += step, j++) {
      sample[j] = activePanelVol[i];
    }
    const rawRange = findDataRange(activePanelVol);
    const rawHist = percentileHistogram(sample);
    const rawPct = percentileWindow(rawHist, 2, 98);
    const rawMidHi = percentileWindow(rawHist, 50, 99.5);
    const rawLoMid = percentileWindow(rawHist, 0.5, 50);

    const logSample = new Float32Array(sample.length);
    for (let i = 0; i < sample.length; i++) logSample[i] = signedLog1p(sample[i]);
    const logHist = percentileHistogram(logSample);
    const logPct = percentileWindow(logHist, 2, 98);
    const logMidHi = percentileWindow(logHist, 50, 99.5);
    const logLoMid = percentileWindow(logHist, 0.5, 50);
    const logMin = signedLog1p(rawRange.min);
    const logMax = signedLog1p(rawRange.max);
    return {
      min: rawRange.min,
      max: rawRange.max,
      p005: rawLoMid.vmin,
      p2: rawPct.vmin,
      p50: rawMidHi.vmin,
      p98: rawPct.vmax,
      p995: rawMidHi.vmax,
      logMin,
      logMax,
      logP005: logLoMid.vmin,
      logP2: logPct.vmin,
      logP50: logMidHi.vmin,
      logP98: logPct.vmax,
      logP995: logMidHi.vmax,
      sampleF32: sample,
    };
  }, [activePanelVol]);

  // WebGPU state & refs
  const [webgpuSupported, setWebgpuSupported] = React.useState(() => VolumeRenderer.isSupported());
  const [webgpuError, setWebgpuError] = React.useState<string>("");
  const [gpuReadyCount, setGpuReadyCount] = React.useState(0);

  const canvasRefs = React.useRef<Map<number, HTMLCanvasElement>>(new Map());
  const overlayRefs = React.useRef<Map<number, HTMLCanvasElement>>(new Map());
  const renderersRef = React.useRef<Map<number, VolumeRenderer>>(new Map());
  const projectedMarkersRef = React.useRef<Map<number, ProjectedMarker[]>>(new Map());
  const diffCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
  const diffOverlayRef = React.useRef<HTMLCanvasElement | null>(null);
  const diffRendererRef = React.useRef<VolumeRenderer | null>(null);

  const [volumeCanvasSize, setVolumeCanvasSize] = React.useState<number>(() => {
    const saved = (viewState as { volume_canvas_size?: unknown } | null)?.volume_canvas_size;
    if (typeof saved === "number" && Number.isFinite(saved)) return clamp(Math.round(saved), 200, 960);
    return clamp(Math.round(panelWidthPx || 450), 200, 960);
  });
  React.useEffect(() => {
    const saved = (viewState as { volume_canvas_size?: unknown } | null)?.volume_canvas_size;
    if (panelWidthPx > 0 && saved == null) setVolumeCanvasSize(clamp(Math.round(panelWidthPx), 200, 960));
  }, [panelWidthPx, viewState]);
  const [volumeResizing, setVolumeResizing] = React.useState(false);
  const volumeResizeStartRef = React.useRef<{ x: number; y: number; size: number } | null>(null);
  const [turntableReverse, setTurntableReverse] = React.useState(false);
  const [clipPanelOpen, setClipPanelOpen] = React.useState(true);
  const [cameraChanged, setCameraChanged] = React.useState(false);

  // Live camera & slider refs for 60–120 fps GPU draws with zero React commits while dragging
  const initialCamera = React.useMemo<CameraState>(() => {
    const base = viewCamera(view || "tilted");
    const cam = (viewState as { camera?: Partial<CameraState> } | null)?.camera;
    if (cam && typeof cam === "object") {
      return {
        yaw: typeof cam.yaw === "number" && Number.isFinite(cam.yaw) ? cam.yaw : base.yaw,
        pitch: typeof cam.pitch === "number" && Number.isFinite(cam.pitch) ? cam.pitch : base.pitch,
        roll: typeof cam.roll === "number" && Number.isFinite(cam.roll) ? cam.roll : base.roll,
        distance: typeof cam.distance === "number" && Number.isFinite(cam.distance) ? clamp(cam.distance, 0.4, 8.0) : base.distance,
        panX: typeof cam.panX === "number" && Number.isFinite(cam.panX) ? cam.panX : base.panX,
        panY: typeof cam.panY === "number" && Number.isFinite(cam.panY) ? cam.panY : base.panY,
      };
    }
    return base;
  }, []);

  const cameraRef = React.useRef<CameraState>(initialCamera);
  const draggingRef = React.useRef(false);
  const rafPendingRef = React.useRef<number | null>(null);
  const hoveredMarkerRef = React.useRef<{ panel: number; idx: number } | null>(null);
  const [hoveredMarkerInfo, setHoveredMarkerInfo] = React.useState<{ panel: number; marker: VolumeMarker } | null>(null);

  // Sync camera if external view_state updates arrive while not dragging
  React.useEffect(() => {
    if (draggingRef.current) return;
    const cam = (viewState as { camera?: Partial<CameraState> } | null)?.camera;
    if (!cam || typeof cam !== "object") return;
    cameraRef.current = {
      yaw: typeof cam.yaw === "number" && Number.isFinite(cam.yaw) ? cam.yaw : cameraRef.current.yaw,
      pitch: typeof cam.pitch === "number" && Number.isFinite(cam.pitch) ? cam.pitch : cameraRef.current.pitch,
      roll: typeof cam.roll === "number" && Number.isFinite(cam.roll) ? cam.roll : cameraRef.current.roll,
      distance: typeof cam.distance === "number" && Number.isFinite(cam.distance) ? clamp(cam.distance, 0.4, 8.0) : cameraRef.current.distance,
      panX: typeof cam.panX === "number" && Number.isFinite(cam.panX) ? cam.panX : cameraRef.current.panX,
      panY: typeof cam.panY === "number" && Number.isFinite(cam.panY) ? cam.panY : cameraRef.current.panY,
    };
    scheduleRender();
  }, [viewState]);

  const liveParamsRef = React.useRef<LiveParamsState>({
    thresholdFloor: thresholdFloor ?? 0.12,
    opacity: volumeOpacity ?? 0.85,
    gamma: gamma ?? 1.0,
    isoLevel: isoLevel ?? 0.35,
    clipMin: [clipZ?.[0] ?? 0, clipRow?.[0] ?? 0, clipCol?.[0] ?? 0],
    clipMax: [clipZ?.[1] ?? 1, clipRow?.[1] ?? 1, clipCol?.[1] ?? 1],
    sliceStretch: sliceStretch ?? 1.0,
    vminPct: imageVminPct ?? 0,
    vmaxPct: imageVmaxPct ?? 100,
  });

  React.useEffect(() => {
    liveParamsRef.current = {
      thresholdFloor: thresholdFloor ?? 0.12,
      opacity: volumeOpacity ?? 0.85,
      gamma: gamma ?? 1.0,
      isoLevel: isoLevel ?? 0.35,
      clipMin: [clipZ?.[0] ?? 0, clipRow?.[0] ?? 0, clipCol?.[0] ?? 0],
      clipMax: [clipZ?.[1] ?? 1, clipRow?.[1] ?? 1, clipCol?.[1] ?? 1],
      sliceStretch: sliceStretch ?? 1.0,
      vminPct: imageVminPct ?? 0,
      vmaxPct: imageVmaxPct ?? 100,
    };
    scheduleRender();
  }, [thresholdFloor, volumeOpacity, gamma, isoLevel, clipZ, clipRow, clipCol, sliceStretch, imageVminPct, imageVmaxPct]);

  // Local clip bounds state for crisp instant UI labels while dragging range sliders
  const [liveClipZ, setLiveClipZ] = React.useState<[number, number]>([clipZ?.[0] ?? 0, clipZ?.[1] ?? 1]);
  const [liveClipRow, setLiveClipRow] = React.useState<[number, number]>([clipRow?.[0] ?? 0, clipRow?.[1] ?? 1]);
  const [liveClipCol, setLiveClipCol] = React.useState<[number, number]>([clipCol?.[0] ?? 0, clipCol?.[1] ?? 1]);
  React.useEffect(() => { setLiveClipZ([clipZ?.[0] ?? 0, clipZ?.[1] ?? 1]); }, [clipZ]);
  React.useEffect(() => { setLiveClipRow([clipRow?.[0] ?? 0, clipRow?.[1] ?? 1]); }, [clipRow]);
  React.useEffect(() => { setLiveClipCol([clipCol?.[0] ?? 0, clipCol?.[1] ?? 1]); }, [clipCol]);

  // Display & Atom / Peak Detection popover state
  const [advancedAnchor, setAdvancedAnchor] = React.useState<HTMLButtonElement | null>(null);
  const [atomsAnchor, setAtomsAnchor] = React.useState<HTMLButtonElement | null>(null);
  const [detectMode, setDetectMode] = React.useState<AtomDetectMode>("contrast");
  const [detectPolarity, setDetectPolarity] = React.useState<"auto" | AtomDetectPolarity>("auto");
  const [detectSensitivity, setDetectSensitivity] = React.useState<number>(0.6);
  const [detectAutoSpacing, setDetectAutoSpacing] = React.useState<boolean>(true);
  const [detectMinSpacing, setDetectMinSpacing] = React.useState<number>(3.0);
  const [detectClassifySpecies, setDetectClassifySpecies] = React.useState<boolean>(true);
  const [detectStatus, setDetectStatus] = React.useState<string>("");

  // Export & Turntable UI state
  const [exportMenuAnchor, setExportMenuAnchor] = React.useState<HTMLButtonElement | null>(null);
  const [exportBusy, setExportBusy] = React.useState(false);
  const [localExportStatus, setLocalExportStatus] = React.useState("");
  const pendingExportRef = React.useRef<PendingSave | null>(null);

  useSaveExportPayload(
    pendingExportRef,
    exportPayload,
    exportPayloadId,
    exportPayloadFilename,
    setExportRequest,
    setExportBusy,
    setLocalExportStatus,
  );

  // Normalized window helper matching WebGPU's applyWindow()
  const computeNormalizedWindow = React.useCallback((vminPct: number, vmaxPct: number, renderer: VolumeRenderer | null): [number, number] => {
    const [volMin, volMax] = renderer ? renderer.getVolumeRange() : [dataStats.min, dataStats.max];
    const baseMin = logScale ? signedLog1p(volMin) : volMin;
    const baseMax = logScale ? signedLog1p(volMax) : volMax;
    const baseSpan = baseMax - baseMin;
    if (!(baseSpan > 0)) return [0, 1];

    if (traitVmin !== null || traitVmax !== null) {
      const loRaw = traitVmin ?? volMin;
      const hiRaw = traitVmax ?? volMax;
      const loVal = logScale ? signedLog1p(loRaw) : loRaw;
      const hiVal = logScale ? signedLog1p(hiRaw) : hiRaw;
      const n0 = clamp((loVal - baseMin) / baseSpan, 0, 1);
      const n1 = clamp((hiVal - baseMin) / baseSpan, 0, 1);
      return [Math.min(n0, n1), Math.max(n0, n1)];
    }

    if (autoContrast && vminPct <= 0.01 && vmaxPct >= 99.99) {
      const smartLo = flip
        ? (logScale ? dataStats.logP005 : dataStats.p005)
        : (logScale ? dataStats.logP50 : dataStats.p50);
      const smartHi = flip
        ? (logScale ? dataStats.logP50 : dataStats.p50)
        : (logScale ? dataStats.logP995 : dataStats.p995);
      const s0 = clamp((smartLo - baseMin) / baseSpan, 0, 1);
      const s1 = clamp((smartHi - baseMin) / baseSpan, 0, 1);
      if (s1 > s0 + 1e-4) return [s0, s1];

      const autoLo = logScale ? dataStats.logP2 : dataStats.p2;
      const autoHi = logScale ? dataStats.logP98 : dataStats.p98;
      const n0 = clamp((autoLo - baseMin) / baseSpan, 0, 1);
      const n1 = clamp((autoHi - baseMin) / baseSpan, 0, 1);
      if (n1 > n0 + 1e-4) return [n0, n1];
    }

    const n0 = clamp(vminPct / 100, 0, 1);
    const n1 = clamp(vmaxPct / 100, 0, 1);
    return [Math.min(n0, n1), Math.max(n0, n1)];
  }, [logScale, flip, traitVmin, traitVmax, autoContrast, dataStats]);

  const bgRgb = React.useMemo<[number, number, number]>(() => VIEWPORT_BG_RGB, []);
  const bgCss = themeInfo.theme === "dark" ? "#0e0f12" : "#f7f8fa";

  const diffDisplayMax = diffResult
    ? (autoContrast ? diffResult.robustMaxAbs : diffResult.maxAbs)
    : 0;

  const renderStateRef = React.useRef({
    renderMode, cmap, logScale, flip, orthographic, showColorbar, showAxes, showClipBox, showMarkers, markerSize,
    markers, voxelSizeA, dimLabels, darkTheme: themeInfo.theme === "dark", bgRgb,
    dispMin: dataStats.min, dispMax: dataStats.max,
    diffActive, resolvedDiffMode, effectiveDiffCmap, diffMaxAbs: diffResult?.maxAbs ?? 0, diffDisplayMax,
  });
  renderStateRef.current = {
    renderMode, cmap, logScale, flip, orthographic, showColorbar, showAxes, showClipBox, showMarkers, markerSize,
    markers, voxelSizeA, dimLabels, darkTheme: themeInfo.theme === "dark", bgRgb,
    dispMin: logScale ? dataStats.logMin : dataStats.min,
    dispMax: logScale ? dataStats.logMax : dataStats.max,
    diffActive, resolvedDiffMode, effectiveDiffCmap, diffMaxAbs: diffResult?.maxAbs ?? 0, diffDisplayMax,
  };

  const renderDiffPanelImmediate = React.useCallback((draft = false) => {
    const renderer = diffRendererRef.current;
    const canvas = diffCanvasRef.current;
    const st = renderStateRef.current;
    if (!st.diffActive || !renderer || !canvas) return;
    const live = liveParamsRef.current;
    const aspectRatio = computePhysicalAspect(numCols, numRows, numSlices, st.voxelSizeA, live.sliceStretch);
    const isSigned = st.resolvedDiffMode === "signed";
    const absVmax = !isSigned && st.diffMaxAbs > 0
      ? Math.max(0.05, Math.min(1, st.diffDisplayMax / st.diffMaxAbs))
      : 1;
    const params: VolumeRenderParams = {
      colIndex: Math.floor(numCols / 2),
      rowIndex: Math.floor(numRows / 2),
      sliceIndex: Math.floor(numSlices / 2),
      numCols,
      numRows,
      numSlices,
      opacity: live.opacity,
      brightness: 1.0,
      slicePlaneMask: 0,
      slicePlaneOpacity: 0,
      logScale: st.logScale,
      flip: st.flip,
      vmin: 0,
      vmax: isSigned ? 1 : absVmax,
      renderMode: st.renderMode,
      thresholdFloor: live.thresholdFloor,
      gamma: live.gamma,
      isoLevel: live.isoLevel,
      clipMin: live.clipMin,
      clipMax: live.clipMax,
      signedDiff: isSigned,
    };
    renderer.render(params, cameraRef.current, st.bgRgb, {
      sliceStretch: live.sliceStretch,
      orthographic: st.orthographic,
      aspectOverride: aspectRatio,
      draft: draft ? { dpr: 1, numSteps: 80 } : undefined,
    });

    const overlayCanvas = diffOverlayRef.current;
    const wCss = canvas.clientWidth;
    const hCss = canvas.clientHeight;
    if (overlayCanvas && wCss > 0 && hCss > 0) {
      const bound = st.diffDisplayMax;
      const barLo = isSigned ? -bound : 0;
      const barHi = bound;
      drawVolumeOverlay(overlayCanvas, wCss, hCss, {
        volumeShape: [numSlices, numRows, numCols],
        aspectRatio,
        camera: cameraRef.current,
        orthographic: st.orthographic,
        clipMin: live.clipMin,
        clipMax: live.clipMax,
        showClipBox: st.showClipBox,
        showAxes: st.showAxes,
        showMarkers: false,
        markerSize: st.markerSize,
        markers: [],
        panelIndex: 0,
        hoveredMarkerIndex: null,
        darkTheme: true,
        dimLabels: st.dimLabels,
        showColorbar: st.showColorbar,
        cmapName: st.effectiveDiffCmap,
        colorbarMin: st.flip ? barHi : barLo,
        colorbarMax: st.flip ? barLo : barHi,
      });
    }
  }, [numCols, numRows, numSlices]);

  const renderPanelImmediate = React.useCallback((panelIdx: number, draft = false) => {
    const renderer = renderersRef.current.get(panelIdx);
    const canvas = canvasRefs.current.get(panelIdx);
    if (!renderer || !canvas) return;
    const live = liveParamsRef.current;
    const st = renderStateRef.current;
    const aspectRatio = computePhysicalAspect(numCols, numRows, numSlices, st.voxelSizeA, live.sliceStretch);
    const [nVmin, nVmax] = computeNormalizedWindow(live.vminPct, live.vmaxPct, renderer);
    const params: VolumeRenderParams = {
      colIndex: Math.floor(numCols / 2),
      rowIndex: Math.floor(numRows / 2),
      sliceIndex: Math.floor(numSlices / 2),
      numCols,
      numRows,
      numSlices,
      opacity: live.opacity,
      brightness: 1.0,
      slicePlaneMask: 0,
      slicePlaneOpacity: 0,
      logScale: st.logScale,
      flip: st.flip,
      vmin: nVmin,
      vmax: nVmax,
      renderMode: st.renderMode,
      thresholdFloor: live.thresholdFloor,
      gamma: live.gamma,
      isoLevel: live.isoLevel,
      clipMin: live.clipMin,
      clipMax: live.clipMax,
    };
    renderer.render(params, cameraRef.current, st.bgRgb, {
      sliceStretch: live.sliceStretch,
      orthographic: st.orthographic,
      aspectOverride: aspectRatio,
      draft: draft ? { dpr: 1, numSteps: 80 } : undefined,
    });

    const overlayCanvas = overlayRefs.current.get(panelIdx) ?? null;
    const wCss = canvas.clientWidth;
    const hCss = canvas.clientHeight;
    if (overlayCanvas && wCss > 0 && hCss > 0) {
      const hoveredIdx = hoveredMarkerRef.current?.panel === panelIdx ? hoveredMarkerRef.current.idx : null;
      const [volMin, volMax] = renderer.getVolumeRange();
      const dispLo = volMin + nVmin * (volMax - volMin);
      const dispHi = volMin + nVmax * (volMax - volMin);
      const projected = drawVolumeOverlay(overlayCanvas, wCss, hCss, {
        volumeShape: [numSlices, numRows, numCols],
        aspectRatio,
        camera: cameraRef.current,
        orthographic: st.orthographic,
        clipMin: live.clipMin,
        clipMax: live.clipMax,
        showClipBox: st.showClipBox,
        showAxes: st.showAxes,
        showMarkers: st.showMarkers,
        markerSize: st.markerSize,
        markers: st.markers ?? [],
        panelIndex: panelIdx,
        hoveredMarkerIndex: hoveredIdx,
        darkTheme: true,
        dimLabels: st.dimLabels,
        showColorbar: st.showColorbar,
        cmapName: st.cmap,
        colorbarMin: st.flip ? dispHi : dispLo,
        colorbarMax: st.flip ? dispLo : dispHi,
      });
      projectedMarkersRef.current.set(panelIdx, projected);
    }
  }, [numCols, numRows, numSlices, computeNormalizedWindow]);

  const renderAllPanels = React.useCallback((draft = false) => {
    for (const pIdx of visiblePanelIndices) {
      renderPanelImmediate(pIdx, draft);
    }
    if (renderStateRef.current.diffActive) {
      renderDiffPanelImmediate(draft);
    }
  }, [visiblePanelIndices, renderPanelImmediate, renderDiffPanelImmediate]);

  const scheduleRender = React.useCallback((draft = false) => {
    if (rafPendingRef.current !== null) return;
    rafPendingRef.current = window.requestAnimationFrame(() => {
      rafPendingRef.current = null;
      renderAllPanels(draft);
    });
  }, [renderAllPanels]);

  React.useEffect(() => () => {
    if (rafPendingRef.current !== null) {
      window.cancelAnimationFrame(rafPendingRef.current);
      rafPendingRef.current = null;
    }
  }, []);

  // Initialize / dispose per-visible-panel WebGPU VolumeRenderers
  React.useEffect(() => {
    if (!VolumeRenderer.isSupported()) {
      setWebgpuSupported(false);
      setWebgpuError("WebGPU (navigator.gpu) is not available in this browser.");
      return;
    }
    let cancelled = false;
    const visibleSet = new Set(visiblePanelIndices);

    // Dispose any panel renderers no longer visible on the active page
    for (const [pIdx, renderer] of renderersRef.current.entries()) {
      if (!visibleSet.has(pIdx)) {
        renderer.dispose();
        renderersRef.current.delete(pIdx);
      }
    }

    const initMissing = async () => {
      for (const pIdx of visiblePanelIndices) {
        if (renderersRef.current.has(pIdx)) continue;
        const canvas = canvasRefs.current.get(pIdx);
        if (!canvas) continue;
        try {
          const renderer = await VolumeRenderer.create(canvas);
          if (cancelled) {
            renderer.dispose();
            return;
          }
          renderersRef.current.set(pIdx, renderer);
          const vol = panelVolumes[pIdx];
          if (vol) renderer.uploadVolume(vol, numCols, numRows, numSlices);
          const lut = COLORMAPS[cmap] ?? COLORMAPS.plasma;
          renderer.uploadColormap(lut);
        } catch (err) {
          if (!cancelled) {
            setWebgpuSupported(false);
            setWebgpuError(err instanceof Error ? err.message : String(err));
          }
          return;
        }
      }
      if (!cancelled) {
        setGpuReadyCount((c) => c + 1);
        scheduleRender();
      }
    };
    initMissing();

    return () => {
      cancelled = true;
    };
  }, [visiblePanelIndices.join(","), panelVolumes, numCols, numRows, numSlices]);

  // Dispose all renderers on unmount
  React.useEffect(() => () => {
    for (const renderer of renderersRef.current.values()) {
      renderer.dispose();
    }
    renderersRef.current.clear();
    diffRendererRef.current?.dispose();
    diffRendererRef.current = null;
  }, []);

  // Initialize / dispose Diff WebGPU renderer and upload diff volume
  React.useEffect(() => {
    if (!diffActive || !diffResult) {
      if (diffRendererRef.current) {
        diffRendererRef.current.dispose();
        diffRendererRef.current = null;
      }
      scheduleRender();
      return;
    }
    if (!VolumeRenderer.isSupported()) return;
    let cancelled = false;
    const ensureAndUpload = async () => {
      if (!diffRendererRef.current) {
        const canvas = diffCanvasRef.current;
        if (!canvas) return;
        try {
          const renderer = await VolumeRenderer.create(canvas);
          if (cancelled) {
            renderer.dispose();
            return;
          }
          diffRendererRef.current = renderer;
        } catch {
          return;
        }
      }
      if (cancelled || !diffRendererRef.current) return;
      const uploadOpts = resolvedDiffMode === "signed" ? { symmetricMaxAbs: diffDisplayMax } : undefined;
      diffRendererRef.current.uploadVolume(diffResult.data, numCols, numRows, numSlices, uploadOpts);
      const lut = COLORMAPS[effectiveDiffCmap] ?? COLORMAPS.RdBu_r ?? COLORMAPS.plasma;
      diffRendererRef.current.uploadColormap(lut);
      setGpuReadyCount((c) => c + 1);
      scheduleRender();
    };
    ensureAndUpload();
    return () => {
      cancelled = true;
    };
  }, [diffActive, diffResult, diffDisplayMax, resolvedDiffMode, effectiveDiffCmap, numCols, numRows, numSlices, scheduleRender]);

  // Re-upload volume data when backing bytes change cleanly
  React.useEffect(() => {
    for (const pIdx of visiblePanelIndices) {
      const renderer = renderersRef.current.get(pIdx);
      const vol = panelVolumes[pIdx];
      if (renderer && vol) {
        renderer.uploadVolume(vol, numCols, numRows, numSlices);
      }
    }
    scheduleRender();
  }, [panelVolumes, numCols, numRows, numSlices, visiblePanelIndices, scheduleRender]);

  // Upload colormap LUT
  React.useEffect(() => {
    const lut = COLORMAPS[cmap] ?? COLORMAPS.plasma;
    for (const pIdx of visiblePanelIndices) {
      renderersRef.current.get(pIdx)?.uploadColormap(lut);
    }
    if (diffRendererRef.current) {
      const diffLut = COLORMAPS[effectiveDiffCmap] ?? COLORMAPS.RdBu_r ?? COLORMAPS.plasma;
      diffRendererRef.current.uploadColormap(diffLut);
    }
    scheduleRender();
  }, [cmap, effectiveDiffCmap, showColorbar, visiblePanelIndices, gpuReadyCount, scheduleRender]);

  // Re-render when React state affecting shader / overlay updates
  React.useEffect(() => {
    scheduleRender();
  }, [
    renderMode, logScale, flip, autoContrast, traitVmin, traitVmax,
    orthographic, showAxes, showClipBox, showMarkers, markerSize, markers,
    diffActive, resolvedDiffMode, effectiveDiffCmap,
    themeInfo.theme, gpuReadyCount, scheduleRender,
  ]);

  // Re-render when container resizes (e.g. Fold8 <-> Studio Display)
  React.useEffect(() => {
    const observers: ResizeObserver[] = [];
    for (const pIdx of visiblePanelIndices) {
      const canvas = canvasRefs.current.get(pIdx);
      if (!canvas || typeof ResizeObserver === "undefined") continue;
      const obs = new ResizeObserver(() => scheduleRender());
      obs.observe(canvas);
      observers.push(obs);
    }
    if (diffActive && diffCanvasRef.current && typeof ResizeObserver !== "undefined") {
      const obs = new ResizeObserver(() => scheduleRender());
      obs.observe(diffCanvasRef.current);
      observers.push(obs);
    }
    return () => { observers.forEach((obs) => obs.disconnect()); };
  }, [visiblePanelIndices.join(","), diffActive, scheduleRender]);

  // Turntable 60 fps animation loop
  React.useEffect(() => {
    if (!turntable) return;
    let rafId = 0;
    let lastTime = performance.now();
    const dir = turntableReverse ? -1 : 1;
    const tick = (now: number) => {
      const dt = Math.min(0.1, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      cameraRef.current = {
        ...cameraRef.current,
        yaw: cameraRef.current.yaw + dir * dt * 0.65 * (turntableSpeed || 1),
      };
      renderAllPanels(false);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      setCameraChanged(true);
      setViewState({ ...(viewState || {}), camera: { ...cameraRef.current } });
    };
  }, [turntable, turntableSpeed, turntableReverse, renderAllPanels]);

  const handleVolumeResizeStart = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setVolumeResizing(true);
    volumeResizeStartRef.current = { x: event.clientX, y: event.clientY, size: volumeCanvasSize };
  }, [volumeCanvasSize]);

  React.useEffect(() => {
    if (!volumeResizing) return;
    const onMove = (e: PointerEvent) => {
      if (!volumeResizeStartRef.current) return;
      const delta = Math.max(e.clientX - volumeResizeStartRef.current.x, e.clientY - volumeResizeStartRef.current.y);
      setVolumeCanvasSize(clamp(Math.round(volumeResizeStartRef.current.size + delta), 200, 960));
    };
    const onUp = () => {
      setVolumeResizing(false);
      volumeResizeStartRef.current = null;
      setViewState({ ...(viewState || {}), volume_canvas_size: volumeCanvasSize });
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [volumeResizing, volumeCanvasSize, viewState, setViewState]);

  // Pointer orbit / pan / wheel zoom (100% camera-locked across ALL visible panels)
  const commitCameraToModel = React.useCallback((changed = true) => {
    setCameraChanged(changed);
    setViewState({ ...(viewState || {}), camera: { ...cameraRef.current } });
  }, [viewState, setViewState]);

  const rollVolumeView = React.useCallback((dir: 1 | -1) => {
    cameraRef.current = {
      ...cameraRef.current,
      roll: (cameraRef.current.roll ?? 0) + (dir * Math.PI) / 2,
    };
    scheduleRender(false);
    commitCameraToModel(true);
  }, [scheduleRender, commitCameraToModel]);

  const handlePointerDown = React.useCallback((panelIdx: number, event: React.PointerEvent<HTMLCanvasElement>) => {
    event.preventDefault();
    (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
    if (panelIdx >= 0 && safePanelCount > 1 && activePanel !== panelIdx) {
      setActivePanel(panelIdx);
    }
    const startX = event.clientX;
    const startY = event.clientY;
    const startCam = { ...cameraRef.current };
    const isPan = event.shiftKey || event.button === 2 || event.buttons === 2;
    draggingRef.current = true;

    const onMove = (moveEvt: PointerEvent) => {
      const dx = moveEvt.clientX - startX;
      const dy = moveEvt.clientY - startY;
      if (isPan) {
        const panScale = 0.0025 * startCam.distance;
        cameraRef.current = {
          ...cameraRef.current,
          panX: clamp(startCam.panX - dx * panScale, -2.5, 2.5),
          panY: clamp(startCam.panY + dy * panScale, -2.5, 2.5),
        };
      } else {
        cameraRef.current = {
          ...cameraRef.current,
          yaw: startCam.yaw - dx * 0.0085,
          pitch: clamp(startCam.pitch + dy * 0.0085, -Math.PI * 0.495, Math.PI * 0.495),
        };
      }
      scheduleRender(false);
    };

    const onUp = () => {
      draggingRef.current = false;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      commitCameraToModel();
      scheduleRender(false);
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  }, [activePanel, safePanelCount, setActivePanel, scheduleRender, commitCameraToModel]);

  const handlePointerMoveHover = React.useCallback((panelIdx: number, event: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingRef.current || !showMarkers) return;
    const projected = projectedMarkersRef.current.get(panelIdx);
    if (!projected || projected.length === 0) {
      if (hoveredMarkerRef.current !== null) {
        hoveredMarkerRef.current = null;
        setHoveredMarkerInfo(null);
      }
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;
    let best: ProjectedMarker | null = null;
    let bestDistSq = 144; // 12 px radius
    for (const pm of projected) {
      const dx = pm.x - mx;
      const dy = pm.y - my;
      const dSq = dx * dx + dy * dy;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        best = pm;
      }
    }
    const nextIdx = best ? best.markerIndex : -1;
    const prev = hoveredMarkerRef.current;
    if ((nextIdx < 0 && prev !== null) || (nextIdx >= 0 && (prev?.panel !== panelIdx || prev?.idx !== nextIdx))) {
      hoveredMarkerRef.current = best ? { panel: panelIdx, idx: best.markerIndex } : null;
      setHoveredMarkerInfo(best ? { panel: panelIdx, marker: best.marker } : null);
      scheduleRender(false);
    }
  }, [showMarkers, scheduleRender]);

  React.useEffect(() => {
    const surfaces: HTMLCanvasElement[] = [];
    for (const pIdx of visiblePanelIndices) {
      const c = canvasRefs.current.get(pIdx);
      if (c) surfaces.push(c);
    }
    if (diffActive && diffCanvasRef.current) {
      surfaces.push(diffCanvasRef.current);
    }
    if (surfaces.length === 0) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      event.stopPropagation();
      const clampedDelta = clamp(event.deltaY, -120, 120);
      const factor = Math.exp(clampedDelta * 0.0016);
      cameraRef.current = {
        ...cameraRef.current,
        distance: clamp(cameraRef.current.distance * factor, 0.35, 7.5),
      };
      scheduleRender(false);
      commitCameraToModel();
    };
    for (const surface of surfaces) {
      surface.addEventListener("wheel", onWheel, { passive: false });
    }
    return () => {
      for (const surface of surfaces) {
        surface.removeEventListener("wheel", onWheel);
      }
    };
  }, [visiblePanelIndices.join(","), diffActive, gpuReadyCount, scheduleRender, commitCameraToModel]);

  const applyViewPreset = React.useCallback((preset: VolumeView) => {
    setTurntable(false);
    setView(preset);
    setCameraChanged(false);
    cameraRef.current = viewCamera(preset);
    scheduleRender(false);
    setViewState({ ...(viewState || {}), camera: { ...cameraRef.current } });
  }, [setTurntable, setView, scheduleRender, viewState, setViewState]);

  const handleResetView = React.useCallback(() => {
    applyViewPreset((view as VolumeView) || "tilted");
  }, [applyViewPreset, view]);

  const handleResetClip = React.useCallback(() => {
    const full: [number, number] = [0, 1];
    liveParamsRef.current.clipMin = [0, 0, 0];
    liveParamsRef.current.clipMax = [1, 1, 1];
    setLiveClipZ(full);
    setLiveClipRow(full);
    setLiveClipCol(full);
    setClipZ(full);
    setClipRow(full);
    setClipCol(full);
    scheduleRender(false);
  }, [setClipZ, setClipRow, setClipCol, scheduleRender]);

  // Auto Peak / Atom detection (runs client-side on active or all visible panels)
  const runAutoAtomDetect = React.useCallback(() => {
    if (panelVolumes.length === 0) return;
    const targetPanels = visiblePanelIndices;
    const polarity: AtomDetectPolarity = detectPolarity === "auto" ? (flip ? "dark" : "bright") : detectPolarity;
    const live = liveParamsRef.current;
    const userKept = (markers || []).filter((m) => m.source !== "auto");
    const detectedAll: VolumeMarker[] = [];
    let summaryText = "";

    for (const pIdx of targetPanels) {
      const vol = panelVolumes[pIdx];
      const renderer = renderersRef.current.get(pIdx) ?? null;
      if (!vol) continue;
      const [volMin, volMax] = renderer ? renderer.getVolumeRange() : [dataStats.min, dataStats.max];
      const [nVmin, nVmax] = computeNormalizedWindow(live.vminPct, live.vmaxPct, renderer);
      const res = detectAtoms3D(vol, numSlices, numRows, numCols, {
        mode: detectMode,
        polarity,
        sensitivity: detectSensitivity,
        minSpacingVox: detectAutoSpacing ? "auto" : detectMinSpacing,
        clipMin: live.clipMin,
        clipMax: live.clipMax,
        dataMin: volMin,
        dataMax: volMax,
        vminNorm: nVmin,
        vmaxNorm: nVmax,
        thresholdFloor: live.thresholdFloor,
        logScale,
        flip,
        classifySpecies: detectClassifySpecies,
        voxelSizeA,
        panel: safePanelCount > 1 ? pIdx : undefined,
      });
      detectedAll.push(...res.markers);
      if (pIdx === targetPanels[0]) {
        const nnTxt = res.spacingA !== null
          ? `NN ${formatNumber(res.spacingA, 2)} Å`
          : res.medianNNVox !== null
            ? `NN ${formatNumber(res.medianNNVox, 1)} px`
            : "";
        summaryText = `${res.markers.length} sites${nnTxt ? ` · ${nnTxt}` : ""} (${Math.round(res.elapsedMs)} ms)`;
      }
    }
    setMarkers([...userKept, ...detectedAll]);
    setShowMarkers(true);
    setDetectStatus(targetPanels.length > 1 ? `${detectedAll.length} sites across ${targetPanels.length} panels` : summaryText);
    scheduleRender(false);
  }, [
    panelVolumes, visiblePanelIndices, detectPolarity, flip, markers, dataStats,
    computeNormalizedWindow, numSlices, numRows, numCols, detectMode, detectSensitivity,
    detectAutoSpacing, detectMinSpacing, logScale, detectClassifySpecies, voxelSizeA,
    safePanelCount, setMarkers, setShowMarkers, scheduleRender,
  ]);

  const runAutoVacuumFloor = React.useCallback(() => {
    if (!activePanelVol) return;
    const activeRenderer = renderersRef.current.get(clamp(activePanel, 0, safePanelCount - 1)) ?? null;
    const [volMin, volMax] = activeRenderer ? activeRenderer.getVolumeRange() : [dataStats.min, dataStats.max];
    const [nVmin, nVmax] = computeNormalizedWindow(liveParamsRef.current.vminPct, liveParamsRef.current.vmaxPct, activeRenderer);
    const est = estimateAutoVacuumFloor(activePanelVol, volMin, volMax, nVmin, nVmax, logScale, flip);
    liveParamsRef.current.thresholdFloor = est;
    setThresholdFloor(est);
    setDetectStatus(`Floor tuned to ${Math.round(est * 100)}%`);
    scheduleRender(false);
  }, [activePanelVol, activePanel, safePanelCount, dataStats, computeNormalizedWindow, logScale, flip, setThresholdFloor, scheduleRender]);

  const handleClearAutoMarkers = React.useCallback(() => {
    setMarkers((markers || []).filter((m) => m.source !== "auto"));
    setDetectStatus("");
    scheduleRender(false);
  }, [markers, setMarkers, scheduleRender]);

  const handleExportCsvMarkers = React.useCallback(() => {
    const list = markers || [];
    if (list.length === 0) return;
    const rows = ["panel,slice,row,col,intensity,species,source"];
    for (const m of list) {
      rows.push([
        m.panel ?? 0,
        m.slice.toFixed(4),
        m.row.toFixed(4),
        m.col.toFixed(4),
        m.intensity !== undefined ? String(m.intensity) : "",
        m.species ?? "",
        m.source ?? "user",
      ].join(","));
    }
    const slug = exportTitleSlug(title, "show3dvolume");
    downloadBlob(new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" }), `${slug}_atoms.csv`);
    setDetectStatus(`Exported ${list.length} sites`);
  }, [markers, title]);

  // Helper to capture one full multi-panel composite at a given camera state
  const captureCompositeAtCamera = React.useCallback(async (
    cam: CameraState,
    widthPx?: number,
    heightPx?: number,
  ): Promise<HTMLCanvasElement | null> => {
    const live = liveParamsRef.current;
    const aspectRatio = computePhysicalAspect(numCols, numRows, numSlices, voxelSizeA, live.sliceStretch);
    const captures: CompositePanelCapture[] = [];
    for (const pIdx of visiblePanelIndices) {
      const renderer = renderersRef.current.get(pIdx);
      if (!renderer) continue;
      const [nVmin, nVmax] = computeNormalizedWindow(live.vminPct, live.vmaxPct, renderer);
      const params: VolumeRenderParams = {
        colIndex: Math.floor(numCols / 2),
        rowIndex: Math.floor(numRows / 2),
        sliceIndex: Math.floor(numSlices / 2),
        numCols,
        numRows,
        numSlices,
        opacity: live.opacity,
        brightness: 1.0,
        slicePlaneMask: 0,
        slicePlaneOpacity: 0,
        logScale,
        flip,
        vmin: nVmin,
        vmax: nVmax,
        renderMode,
        thresholdFloor: live.thresholdFloor,
        gamma: live.gamma,
        isoLevel: live.isoLevel,
        clipMin: live.clipMin,
        clipMax: live.clipMax,
      };
      const rgba = await renderer.captureRgba(
        params,
        cam,
        bgRgb,
        { sliceStretch: live.sliceStretch, orthographic, aspectOverride: aspectRatio },
        widthPx,
        heightPx,
      );
      if (!rgba) continue;
      const [volMin, volMax] = renderer.getVolumeRange();
      const dispLo = volMin + nVmin * (volMax - volMin);
      const dispHi = volMin + nVmax * (volMax - volMin);
      const overlayOpts: OverlayDrawOptions = {
        volumeShape: [numSlices, numRows, numCols],
        aspectRatio,
        camera: cam,
        orthographic,
        clipMin: live.clipMin,
        clipMax: live.clipMax,
        showClipBox,
        showAxes,
        showMarkers,
        markerSize,
        markers: markers ?? [],
        panelIndex: pIdx,
        hoveredMarkerIndex: null,
        darkTheme: true,
        dimLabels,
        showColorbar,
        cmapName: cmap,
        colorbarMin: flip ? dispHi : dispLo,
        colorbarMax: flip ? dispLo : dispHi,
      };
      captures.push({
        title: panelTitles?.[pIdx] ?? (visiblePanelIndices.length > 1 ? `Panel ${pIdx + 1}` : ""),
        rgba,
        overlayOpts,
      });
    }
    if (diffActive && diffRendererRef.current && diffResult) {
      const isSigned = resolvedDiffMode === "signed";
      const absVmax = !isSigned && diffResult.maxAbs > 0
        ? Math.max(0.05, Math.min(1, diffDisplayMax / diffResult.maxAbs))
        : 1;
      const diffParams: VolumeRenderParams = {
        colIndex: Math.floor(numCols / 2),
        rowIndex: Math.floor(numRows / 2),
        sliceIndex: Math.floor(numSlices / 2),
        numCols,
        numRows,
        numSlices,
        opacity: live.opacity,
        brightness: 1.0,
        slicePlaneMask: 0,
        slicePlaneOpacity: 0,
        logScale,
        flip,
        vmin: 0,
        vmax: isSigned ? 1 : absVmax,
        renderMode,
        thresholdFloor: live.thresholdFloor,
        gamma: live.gamma,
        isoLevel: live.isoLevel,
        clipMin: live.clipMin,
        clipMax: live.clipMax,
        signedDiff: isSigned,
      };
      const diffRgba = await diffRendererRef.current.captureRgba(
        diffParams,
        cam,
        bgRgb,
        { sliceStretch: live.sliceStretch, orthographic, aspectOverride: aspectRatio },
        widthPx,
        heightPx,
      );
      if (diffRgba) {
        const barLo = isSigned ? -diffDisplayMax : 0;
        const barHi = diffDisplayMax;
        const labelA = panelTitles?.[diffIdxA] || `P${diffIdxA + 1}`;
        const labelB = panelTitles?.[diffIdxB] || `P${diffIdxB + 1}`;
        captures.push({
          title: isSigned ? `Diff (${labelB} − ${labelA})` : `|${labelB} − ${labelA}|`,
          rgba: diffRgba,
          overlayOpts: {
            volumeShape: [numSlices, numRows, numCols],
            aspectRatio,
            camera: cam,
            orthographic,
            clipMin: live.clipMin,
            clipMax: live.clipMax,
            showClipBox,
            showAxes,
            showMarkers: false,
            markerSize,
            markers: [],
            panelIndex: 0,
            hoveredMarkerIndex: null,
            darkTheme: true,
            dimLabels,
            showColorbar,
            cmapName: effectiveDiffCmap,
            colorbarMin: flip ? barHi : barLo,
            colorbarMax: flip ? barLo : barHi,
          },
        });
      }
    }
    if (captures.length === 0) return null;
    return renderCompositeExportCanvas(captures, bgCss, themeColors.text);
  }, [
    numCols, numRows, numSlices, voxelSizeA, visiblePanelIndices, computeNormalizedWindow,
    logScale, flip, renderMode, bgRgb, orthographic, showClipBox, showAxes, showMarkers,
    markerSize, markers, themeInfo.theme, dimLabels, panelTitles, bgCss, themeColors.text,
    diffActive, diffResult, resolvedDiffMode, diffIdxA, diffIdxB, effectiveDiffCmap, showColorbar, cmap,
  ]);

  const handleExportPng = React.useCallback(async () => {
    setExportMenuAnchor(null);
    setExportBusy(true);
    setLocalExportStatus("Capturing PNG...");
    try {
      const composite = await captureCompositeAtCamera(cameraRef.current);
      if (!composite) {
        setLocalExportStatus("Export failed: WebGPU unavailable");
        setExportBusy(false);
        return;
      }
      const slug = exportTitleSlug(title, "show3dvolume");
      composite.toBlob((blob) => {
        if (blob) {
          downloadBlob(blob, `${slug}_${renderMode}.png`);
          setLocalExportStatus(`Saved PNG (${formatSavedBytes(blob.size)})`);
        } else {
          setLocalExportStatus("Export failed: empty PNG");
        }
        setExportBusy(false);
      }, "image/png");
    } catch (err) {
      setLocalExportStatus(`Export failed: ${err instanceof Error ? err.message : String(err)}`);
      setExportBusy(false);
    }
  }, [captureCompositeAtCamera, title, renderMode]);

  const handleExportGif = React.useCallback(async () => {
    setExportMenuAnchor(null);
    setExportBusy(true);
    const nFrames = 36;
    const baseCam = { ...cameraRef.current };
    try {
      const frames: Uint8Array[] = [];
      let gifW = 0;
      let gifH = 0;
      const targetSize = visiblePanelIndices.length + (diffActive ? 1 : 0) > 1 ? 340 : 420;
      for (let i = 0; i < nFrames; i++) {
        setLocalExportStatus(`Encoding GIF ${i + 1}/${nFrames}...`);
        const cam = { ...baseCam, yaw: baseCam.yaw + (i / nFrames) * Math.PI * 2 };
        const composite = await captureCompositeAtCamera(cam, targetSize, targetSize);
        if (!composite) break;
        gifW = composite.width;
        gifH = composite.height;
        const ctx = composite.getContext("2d");
        if (!ctx) break;
        const img = ctx.getImageData(0, 0, gifW, gifH);
        frames.push(quantizeRgbaForBrowserGif(img.data));
      }
      if (frames.length === 0 || gifW <= 0 || gifH <= 0) {
        setLocalExportStatus("Export failed: no frames captured");
        setExportBusy(false);
        return;
      }
      const gifBytes = encodeIndexedGif(gifW, gifH, frames, 6);
      const blob = new Blob([gifBytes as BlobPart], { type: "image/gif" });
      const slug = exportTitleSlug(title, "show3dvolume");
      downloadBlob(blob, `${slug}_orbit.gif`);
      setLocalExportStatus(`Saved GIF (${formatSavedBytes(blob.size)})`);
    } catch (err) {
      setLocalExportStatus(`Export failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExportBusy(false);
    }
  }, [visiblePanelIndices.length, diffActive, captureCompositeAtCamera, title]);

  const handleExportVideo = React.useCallback(async () => {
    setExportMenuAnchor(null);
    const mime = pickSupportedVideoMime();
    if (!mime) {
      setLocalExportStatus("Video export unsupported in this browser; use GIF");
      return;
    }
    setExportBusy(true);
    const nFrames = 60;
    const baseCam = { ...cameraRef.current };
    try {
      const targetSize = visiblePanelIndices.length + (diffActive ? 1 : 0) > 1 ? 420 : 512;
      const streamCanvas = document.createElement("canvas");
      const first = await captureCompositeAtCamera(baseCam, targetSize, targetSize);
      if (!first) {
        setLocalExportStatus("Export failed: WebGPU unavailable");
        setExportBusy(false);
        return;
      }
      streamCanvas.width = first.width;
      streamCanvas.height = first.height;
      const sCtx = streamCanvas.getContext("2d");
      const stream = streamCanvas.captureStream?.(30);
      if (!sCtx || !stream) {
        setLocalExportStatus("Video stream unsupported");
        setExportBusy(false);
        return;
      }
      const chunks: BlobPart[] = [];
      const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 6_000_000 });
      recorder.ondataavailable = (ev) => { if (ev.data.size > 0) chunks.push(ev.data); };
      const stopped = new Promise<void>((resolve) => { recorder.onstop = () => resolve(); });
      recorder.start();

      for (let i = 0; i < nFrames; i++) {
        setLocalExportStatus(`Recording video ${i + 1}/${nFrames}...`);
        const cam = { ...baseCam, yaw: baseCam.yaw + (i / nFrames) * Math.PI * 2 };
        const frameCanvas = i === 0 ? first : await captureCompositeAtCamera(cam, targetSize, targetSize);
        if (frameCanvas) {
          sCtx.clearRect(0, 0, streamCanvas.width, streamCanvas.height);
          sCtx.drawImage(frameCanvas, 0, 0);
        }
        await new Promise((r) => window.setTimeout(r, 24));
      }
      recorder.stop();
      await stopped;
      const ext = mime.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(chunks, { type: mime });
      const slug = exportTitleSlug(title, "show3dvolume");
      downloadBlob(blob, `${slug}_orbit.${ext}`);
      setLocalExportStatus(`Saved ${ext.toUpperCase()} (${formatSavedBytes(blob.size)})`);
    } catch (err) {
      setLocalExportStatus(`Video failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExportBusy(false);
    }
  }, [visiblePanelIndices.length, diffActive, captureCompositeAtCamera, title]);

  const handleExportHtml = React.useCallback(async (encoding: "full" | "uint8") => {
    setExportMenuAnchor(null);
    const slug = exportTitleSlug(title, "show3dvolume");
    const suffix = encoding === "uint8" ? "quantized" : "exact";
    const filename = `${slug}_${numSlices}x${numRows}x${numCols}_${suffix}.html`;
    setExportBusy(true);
    setLocalExportStatus(`Preparing ${filename}...`);
    const handle = await pickSaveHandle(filename, HTML_PICKER_TYPE, setExportBusy, setLocalExportStatus);
    if (handle === undefined) return;
    const requestId = `show3dvolume-export-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    pendingExportRef.current = { id: requestId, filename, handle };
    setExportRequest(JSON.stringify({ id: requestId, encoding, filename }));
  }, [title, numSlices, numRows, numCols, setExportRequest]);

  const canDownloadCurrentHtml = Boolean(standaloneWidgetStaticHtmlFromDocument());
  const handleStandaloneHtmlDownload = React.useCallback(() => {
    setExportMenuAnchor(null);
    const staticHtml = standaloneWidgetStaticHtmlFromDocument();
    if (!staticHtml) return;
    model.set("view_state", { ...(viewState || {}), camera: { ...cameraRef.current } });
    const htmlText = standaloneHtmlWithCurrentWidgetState(model, staticHtml, SHOW3DVOLUME_STANDALONE_KEYS);
    const slug = exportTitleSlug(title, "show3dvolume");
    downloadBlob(new Blob([htmlText], { type: "text/html;charset=utf-8" }), `${slug}_current.html`);
    setLocalExportStatus(`Saved current HTML (${formatSavedBytes(htmlText.length)})`);
  }, [model, viewState, title]);

  // Keyboard shortcuts
  const handleKeyDown = React.useCallback((event: React.KeyboardEvent<HTMLDivElement>) => {
    if (shouldIgnoreWidgetShortcut(event.target)) return;
    if (event.key === " ") {
      event.preventDefault();
      setTurntable(!turntable);
    } else if (event.key === "r" || event.key === "R") {
      event.preventDefault();
      handleResetView();
    } else if (event.key === "1") {
      applyViewPreset("tilted");
    } else if (event.key === "2") {
      applyViewPreset("top");
    } else if (event.key === "3") {
      applyViewPreset("side");
    }
  }, [turntable, setTurntable, handleResetView, applyViewPreset]);

  // Derived labels & layout sizing
  const controlsVisible = showControls && !controlsCollapsed;
  const labels = Array.isArray(dimLabels) && dimLabels.length === 3 ? dimLabels : ["slice", "row", "col"];
  const calStr = voxelSizeA?.some((v) => v > 0)
    ? `${formatPhysicalLength(numSlices, voxelSizeA[0] || 0)} × ${formatPhysicalLength(numRows, voxelSizeA[1] || 0)} × ${formatPhysicalLength(numCols, voxelSizeA[2] || 0)}`
    : `${numSlices} × ${numRows} × ${numCols}`;
  const displayTitle = title || "Show3DVolume";

  const boundsMin = logScale ? dataStats.logMin : dataStats.min;
  const boundsMax = logScale ? dataStats.logMax : dataStats.max;

  const isClipped = liveClipZ[0] > 0.001 || liveClipZ[1] < 0.999 || liveClipRow[0] > 0.001 || liveClipRow[1] < 0.999 || liveClipCol[0] > 0.001 || liveClipCol[1] < 0.999;
  const totalPayloadBytes = (rawVolumeAll?.byteLength ?? 0);
  const exactHtmlEstimate = formatEstimatedHtmlSize(totalPayloadBytes);
  const quantizedHtmlEstimate = formatEstimatedHtmlSize(panelStride * safePanelCount);
  const autoCount = (markers || []).filter((m) => m.source === "auto").length;
  const totalMarkersCount = (markers || []).length;

  // Exact Show3DSlices design tokens
  const controlLabel = { fontSize: 10, color: themeColors.text, lineHeight: 1.2 };
  const controlRowHeight = 28;
  const denseControlRow = {
    ...controlRow,
    minHeight: controlRowHeight,
    py: 0.25,
    boxSizing: "border-box" as const,
  };
  const panelControlRow = {
    ...denseControlRow,
    border: `1px solid ${themeColors.border}`,
    bgcolor: themeColors.controlBg,
    boxSizing: "border-box" as const,
  };
  const inlineVolumeControlRow = {
    ...denseControlRow,
    px: 0,
    py: 0,
    minHeight: 22,
    width: "fit-content",
    maxWidth: "100%",
    flexWrap: "wrap" as const,
    rowGap: `${SPACING.XS}px`,
    alignSelf: "flex-start",
  };
  const controlPair = {
    display: "inline-flex",
    alignItems: "center",
    gap: `${SPACING.SM}px`,
    flexWrap: "nowrap" as const,
    flexShrink: 0,
  };
  const denseSelect = {
    ...controlPanel.select,
    borderRadius: 0,
    bgcolor: themeColors.controlBg,
    color: themeColors.text,
    height: 22,
    fontSize: 10,
    "& .MuiSelect-select": { py: 0.25, px: 1 },
    "& .MuiOutlinedInput-notchedOutline": { borderRadius: 0, borderColor: themeColors.border },
    "&:hover .MuiOutlinedInput-notchedOutline": { borderColor: themeColors.accent },
  };
  const resizeHandleSx = {
    position: "absolute",
    bottom: 0,
    right: 0,
    width: 16,
    height: 16,
    cursor: "nwse-resize",
    opacity: 0.6,
    background: `linear-gradient(135deg, transparent 50%, ${themeColors.accent} 50%)`,
    touchAction: "none",
    "@media (pointer: coarse)": { opacity: 0.9, "&::before": { content: '""', position: "absolute", inset: -14 } },
    zIndex: 5,
    "&:hover": { opacity: 1 },
  };
  const multiPanel = visiblePanelIndices.length > 1;
  const totalVisibleSlots = visiblePanelIndices.length + (diffActive ? 1 : 0);
  const effectivePanelW = totalVisibleSlots >= 3
    ? Math.min(volumeCanvasSize, 360)
    : multiPanel
      ? Math.min(volumeCanvasSize, 420)
      : volumeCanvasSize;
  const stageTotalW = totalVisibleSlots * effectivePanelW;
  const diffLabelA = panelTitles?.[diffIdxA] || `P${diffIdxA + 1}`;
  const diffLabelB = panelTitles?.[diffIdxB] || `P${diffIdxB + 1}`;
  const histogramW = 110;
  const histogramH = controlRowHeight * 2 + SPACING.XS;

  const themedMenuProps = {
    ...upwardMenuProps,
    slotProps: {
      paper: { sx: { borderRadius: 0, bgcolor: themeColors.controlBg, color: themeColors.text, border: `1px solid ${themeColors.border}` } },
    },
  };

  const activeClipRangeSliderSx = {
    ...sliderStyles.small,
    width: 76,
    minWidth: 56,
    flexShrink: 0,
    "& .MuiSlider-valueLabel": { fontSize: 10, padding: "2px 4px", borderRadius: 0 },
  };

  return (
    <Box
      className="show3dvolume-root"
      data-quantem-volume-webgpu={webgpuSupported ? "true" : "false"}
      tabIndex={0}
      onKeyDown={handleKeyDown}
      sx={{
        p: 2,
        bgcolor: themeColors.bg,
        color: themeColors.text,
        fontFamily: WIDGET_UI_FONT,
        width: "fit-content",
        maxWidth: "100%",
        boxSizing: "border-box",
        overflowX: "clip",
        position: "relative",
        outline: "none",
        "&:focus::after": { content: '""', position: "absolute", inset: 0, pointerEvents: "none", zIndex: 20, boxShadow: "inset 0 0 0 2px #0af" },
        "& canvas": { display: "block" },
      }}
    >
      {/* Header row matching Show3DSlices: title + RenderPathBadge + InfoTooltip left, flat actions right */}
      <Box sx={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: `${SPACING.SM}px`, width: stageTotalW, maxWidth: "100%", mb: `${SPACING.XS}px` }}>
        {showTitle ? (
          <Typography
            variant="caption"
            sx={{
              fontSize: 11,
              fontWeight: "bold",
              color: themeColors.accent,
              display: "inline-flex",
              alignItems: "center",
              flexWrap: "wrap",
              minHeight: 16,
              lineHeight: "16px",
              whiteSpace: "normal",
              overflowWrap: "anywhere",
            }}
          >
            {displayTitle}
            <RenderPathBadge colors={themeColors} />
            <InfoTooltip
              theme={themeInfo.theme}
              text={
                <Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>
                  <MetadataSection
                    rows={[
                      ...(isPaged ? [["Pages", `${safeNPages} (${pageLabels?.[safePageIdx] || `Page ${safePageIdx + 1}`})`] as [string, React.ReactNode]] : []),
                      ...(multiPanel ? [["Panels", String(visiblePanelIndices.length)] as [string, React.ReactNode]] : []),
                      ["Shape", `${numSlices} × ${numRows} × ${numCols}`],
                      ["Physical", calStr],
                      ["Axes", labels.join(", ")],
                      ["Sampling", voxelSizeA?.some((s) => s > 0) ? `${voxelSizeA.map((s) => formatNumber(s, 3)).join(" × ")} Å/vx` : "not set, lengths in px"],
                      ["Render", `${renderMode} · ${orthographic ? "orthographic" : "perspective"}`],
                    ]}
                  />
                  <Typography sx={{ fontSize: 11, fontWeight: "bold" }}>Controls</Typography>
                  <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>
                    Alpha composites emission-absorption raymarching; MIP shows maximum intensity; Iso renders a gradient-shaded 3D surface.
                  </Typography>
                  <Typography sx={{ fontSize: 11, lineHeight: 1.4 }}>
                    Multi-panel cameras are locked: orbit, pan, and zoom synchronize across every panel in real time.
                  </Typography>
                  <KeyboardShortcuts
                    items={[
                      ["Drag", "Orbit (locked panels)"],
                      ["Shift+Drag", "Pan"],
                      ["Wheel", "Zoom"],
                      ["Dbl-click", "Reset view"],
                      ["Space", "Turntable"],
                      ["1 / 2 / 3", "Tilted / Top / Side"],
                      ["R", "Reset view"],
                    ]}
                  />
                </Box>
              }
            />
          </Typography>
        ) : <Box />}

        <Box sx={{ ...controlRow, py: 0, px: 0, minHeight: 22, flexWrap: "wrap", maxWidth: "100%" }}>
          {isPaged && (
            <Select
              size="small"
              value={safePageIdx}
              onChange={(e) => setPageIdx(Number(e.target.value))}
              aria-label="Select volume page"
              MenuProps={themedMenuProps}
              sx={denseSelect}
            >
              {Array.from({ length: safeNPages }, (_, i) => (
                <MenuItem key={i} value={i}>{pageLabels?.[i] || `Page ${i + 1}`}</MenuItem>
              ))}
            </Select>
          )}
          {showControls && (
            <Button
              size="small"
              sx={compactButton}
              onClick={() => setControlsCollapsed(!controlsCollapsed)}
              aria-label={controlsCollapsed ? "Show controls" : "Hide controls"}
            >
              {controlsCollapsed ? "Controls" : "Hide"}
            </Button>
          )}

          <Button
            size="small"
            disabled={exportBusy}
            onClick={(e) => setExportMenuAnchor(e.currentTarget)}
            aria-label="Export 3D volume menu"
            aria-haspopup="menu"
            sx={compactButton}
          >
            {exportBusy ? "Exporting" : "Export"}
          </Button>
          <Menu
            anchorEl={exportMenuAnchor}
            open={Boolean(exportMenuAnchor)}
            onClose={() => setExportMenuAnchor(null)}
            {...themedMenuProps}
          >
            <MenuItem onClick={handleExportPng} disabled={!webgpuSupported}>Snapshot PNG</MenuItem>
            <MenuItem onClick={handleExportGif} disabled={!webgpuSupported}>Turntable GIF (360°)</MenuItem>
            <MenuItem onClick={handleExportVideo} disabled={!webgpuSupported}>Turntable Video (MP4/WebM)</MenuItem>
            {exportEnabled && <MenuItem onClick={() => handleExportHtml("full")}>Exact float32 ({exactHtmlEstimate})</MenuItem>}
            {exportEnabled && <MenuItem onClick={() => handleExportHtml("uint8")}>Quantized uint8 ({quantizedHtmlEstimate})</MenuItem>}
            {canDownloadCurrentHtml && <MenuItem onClick={handleStandaloneHtmlDownload}>Download Current HTML</MenuItem>}
          </Menu>
        </Box>
      </Box>

      {/* Inline volume controls directly above the 3D canvas(es) — exact Show3DSlices bar */}
      {controlsVisible && (
        <Box sx={{ ...inlineVolumeControlRow, mb: `${SPACING.XS}px`, maxWidth: "100%" }}>
          <Box sx={controlPair}>
            <Typography sx={controlLabel}>Mode</Typography>
            <ToggleButtonGroup
              size="small"
              exclusive
              value={renderMode}
              onChange={(_, next) => { if (next) setRenderMode(next as VolumeRenderMode); }}
              aria-label="3D render mode"
              sx={{ height: 18, "& .MuiToggleButtonGroup-grouped": { m: 0 } }}
            >
              {RENDER_MODES.map((m) => (
                <ToggleButton
                  key={m.value}
                  value={m.value}
                  title={m.tip}
                  aria-label={`${m.label} render mode`}
                  sx={planeToggleButtonSx}
                >
                  {m.label}
                </ToggleButton>
              ))}
            </ToggleButtonGroup>
          </Box>
          <Box sx={controlPair}>
            <Typography sx={controlLabel}>Ortho</Typography>
            <Switch
              checked={Boolean(orthographic)}
              onChange={(event) => setOrthographic(event.target.checked)}
              size="small"
              sx={switchStyles.small}
              slotProps={switchInputSlot("Toggle orthographic 3D projection")}
            />
          </Box>
          <Box sx={controlPair}>
            <Typography sx={controlLabel}>Floor</Typography>
            <LiveNumberSlider
              value={thresholdFloor}
              min={0}
              max={0.95}
              step={0.01}
              ariaLabel="Vacuum threshold floor"
              sx={{ ...sliderStyles.small, width: 52 }}
              onLiveChange={(val) => {
                liveParamsRef.current.thresholdFloor = val;
                scheduleRender(true);
              }}
              onCommit={(val) => {
                liveParamsRef.current.thresholdFloor = val;
                setThresholdFloor(val);
                scheduleRender(false);
              }}
            />
          </Box>
          <Box sx={controlPair}>
            <Typography sx={controlLabel}>Vol Strength</Typography>
            <LiveNumberSlider
              value={volumeOpacity}
              min={0}
              max={1}
              step={0.02}
              ariaLabel="Volume opacity strength"
              sx={{ ...sliderStyles.small, width: 52 }}
              onLiveChange={(val) => {
                liveParamsRef.current.opacity = val;
                scheduleRender(true);
              }}
              onCommit={(val) => {
                liveParamsRef.current.opacity = val;
                setVolumeOpacity(val);
                scheduleRender(false);
              }}
            />
          </Box>
          <Box sx={controlPair}>
            <Typography sx={controlLabel}>Gamma</Typography>
            <LiveNumberSlider
              value={gamma}
              min={0.2}
              max={3.0}
              step={0.05}
              ariaLabel="Transfer function gamma"
              sx={{ ...sliderStyles.small, width: 46 }}
              onLiveChange={(val) => {
                liveParamsRef.current.gamma = val;
                scheduleRender(true);
              }}
              onCommit={(val) => {
                liveParamsRef.current.gamma = val;
                setGamma(val);
                scheduleRender(false);
              }}
            />
          </Box>
          {renderMode === "isosurface" && (
            <Box sx={controlPair}>
              <Typography sx={controlLabel}>Iso</Typography>
              <LiveNumberSlider
                value={isoLevel}
                min={0.05}
                max={0.95}
                step={0.01}
                ariaLabel="Isosurface level"
                sx={{ ...sliderStyles.small, width: 48 }}
                onLiveChange={(val) => {
                  liveParamsRef.current.isoLevel = val;
                  scheduleRender(true);
                }}
                onCommit={(val) => {
                  liveParamsRef.current.isoLevel = val;
                  setIsoLevel(val);
                  scheduleRender(false);
                }}
              />
            </Box>
          )}
        </Box>
      )}

      {/* Multi-Panel Camera-Locked WebGPU Stage */}
      {webgpuSupported ? (
        <Box sx={{ display: "flex", flexWrap: "wrap", alignItems: "flex-start", gap: 0, maxWidth: "100%" }}>
          {visiblePanelIndices.map((pIdx) => {
            const pTitle = panelTitles?.[pIdx] ?? (multiPanel ? `Panel ${pIdx + 1}` : "");
            const panelMarkerCount = (markers || []).filter((m) => m.panel === undefined || m.panel === null || m.panel === pIdx).length;
            const isActive = pIdx === activePanel;
            return (
              <Box key={pIdx} data-panel-index={pIdx} sx={{ display: "flex", flexDirection: "column", maxWidth: "100%" }}>
                {pTitle && (
                  <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", px: "4px", boxSizing: "border-box", mb: "2px" }}>
                    <Typography sx={{ fontSize: 11, fontWeight: multiPanel && isActive ? "bold" : "normal", color: multiPanel && isActive ? themeColors.accent : themeColors.text }}>
                      {pTitle}
                    </Typography>
                    {panelMarkerCount > 0 && showMarkers && (
                      <Typography sx={{ fontSize: 10, fontFamily: "monospace", color: themeColors.textMuted }}>
                        {panelMarkerCount} sites
                      </Typography>
                    )}
                  </Box>
                )}
                <Box
                  sx={{
                    width: effectivePanelW,
                    maxWidth: "100%",
                    aspectRatio: "1 / 1",
                    bgcolor: VIEWPORT_BG_CSS,
                    position: "relative",
                    overflow: "hidden",
                    boxSizing: "border-box",
                  }}
                >
                  <canvas
                    ref={(el) => {
                      if (el) canvasRefs.current.set(pIdx, el);
                      else canvasRefs.current.delete(pIdx);
                    }}
                    onPointerDown={(e) => handlePointerDown(pIdx, e)}
                    onPointerMove={(e) => handlePointerMoveHover(pIdx, e)}
                    onPointerLeave={() => {
                      if (hoveredMarkerRef.current?.panel === pIdx) {
                        hoveredMarkerRef.current = null;
                        setHoveredMarkerInfo(null);
                        scheduleRender(false);
                      }
                    }}
                    onDoubleClick={handleResetView}
                    onContextMenu={(e) => e.preventDefault()}
                    aria-label={pTitle ? `${pTitle} 3D WebGPU volume canvas` : "3D WebGPU volume canvas"}
                    style={{ width: "100%", height: "100%", cursor: "grab", touchAction: "none" }}
                  />
                  <canvas
                    ref={(el) => {
                      if (el) overlayRefs.current.set(pIdx, el);
                      else overlayRefs.current.delete(pIdx);
                    }}
                    style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
                  />

                  {cameraChanged && (
                    <Button
                      size="small"
                      sx={{
                        ...compactButton,
                        position: "absolute",
                        top: 4,
                        right: 4,
                        minWidth: 0,
                        px: 0.75,
                        bgcolor: "rgba(18, 20, 26, 0.78)",
                        color: "#e6edf3",
                        "&:hover": { bgcolor: "rgba(30, 34, 42, 0.94)" },
                      }}
                      onClick={(event) => {
                        event.stopPropagation();
                        handleResetView();
                      }}
                      aria-label="Reset camera view"
                    >
                      Reset View
                    </Button>
                  )}

                  {hoveredMarkerInfo && hoveredMarkerInfo.panel === pIdx && (
                    <Box
                      sx={{
                        position: "absolute",
                        top: 4,
                        left: 4,
                        px: 0.75,
                        py: 0.25,
                        bgcolor: "rgba(0, 0, 0, 0.78)",
                        color: "#fff",
                        fontSize: 10,
                        fontFamily: "monospace",
                        pointerEvents: "none",
                      }}
                    >
                      {hoveredMarkerInfo.marker.label ? `${hoveredMarkerInfo.marker.label} · ` : ""}
                      ({hoveredMarkerInfo.marker.slice.toFixed(1)}, {hoveredMarkerInfo.marker.row.toFixed(1)}, {hoveredMarkerInfo.marker.col.toFixed(1)})
                      {hoveredMarkerInfo.marker.intensity !== undefined ? ` · ${formatNumber(hoveredMarkerInfo.marker.intensity, 3)}` : ""}
                    </Box>
                  )}

                  <Box onPointerDown={handleVolumeResizeStart} sx={resizeHandleSx} />
                </Box>
              </Box>
            );
          })}
          {diffActive && (
            <Box data-panel-diff="true" sx={{ display: "flex", flexDirection: "column", maxWidth: "100%" }}>
              <Box sx={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 1, px: "4px", boxSizing: "border-box", mb: "2px", maxWidth: effectivePanelW }}>
                <Typography sx={{ fontSize: 11, fontWeight: "bold", color: themeColors.accent, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", minWidth: 0 }}>
                  {resolvedDiffMode === "signed" ? `Diff (${diffLabelB} − ${diffLabelA})` : `|${diffLabelB} − ${diffLabelA}|`}
                </Typography>
                {diffResult && (
                  <Typography sx={{ fontSize: 10, fontFamily: "monospace", color: themeColors.textMuted, whiteSpace: "nowrap", flexShrink: 0 }}>
                    RMSE {formatNumber(diffResult.rmse, 3)} · r={diffResult.pearsonR.toFixed(3)}
                  </Typography>
                )}
              </Box>
              <Box
                sx={{
                  width: effectivePanelW,
                  maxWidth: "100%",
                  aspectRatio: "1 / 1",
                  bgcolor: VIEWPORT_BG_CSS,
                  position: "relative",
                  overflow: "hidden",
                  boxSizing: "border-box",
                }}
              >
                <canvas
                  ref={(el) => { diffCanvasRef.current = el; }}
                  onPointerDown={(e) => handlePointerDown(-1, e)}
                  onDoubleClick={handleResetView}
                  onContextMenu={(e) => e.preventDefault()}
                  aria-label="3D WebGPU diff volume canvas"
                  style={{ width: "100%", height: "100%", cursor: "grab", touchAction: "none" }}
                />
                <canvas
                  ref={(el) => { diffOverlayRef.current = el; }}
                  style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
                />
                {cameraChanged && (
                  <Button
                    size="small"
                    sx={{
                      ...compactButton,
                      position: "absolute",
                      top: 4,
                      right: 4,
                      minWidth: 0,
                      px: 0.75,
                      bgcolor: "rgba(18, 20, 26, 0.78)",
                      color: "#e6edf3",
                      "&:hover": { bgcolor: "rgba(30, 34, 42, 0.94)" },
                    }}
                    onClick={(event) => {
                      event.stopPropagation();
                      handleResetView();
                    }}
                    aria-label="Reset camera view"
                  >
                    Reset View
                  </Button>
                )}
                <Box onPointerDown={handleVolumeResizeStart} sx={resizeHandleSx} />
              </Box>
            </Box>
          )}
        </Box>
      ) : (
        <Box sx={{ p: 2, border: `1px solid ${themeColors.border}`, color: themeColors.textMuted, fontSize: 12 }}>
          Show3DVolume requires WebGPU. {webgpuError || "Check browser GPU settings."}
        </Box>
      )}

      {/* Inline bottom View & Turntable row — matching Show3DSlices directly under the 3D box */}
      {webgpuSupported && (
        <Box sx={{ ...inlineVolumeControlRow, mt: "2px" }}>
          <Typography sx={controlLabel}>View</Typography>
          {VOLUME_VIEW_PRESETS.map(({ value, label, description }) => (
            <Button
              key={value}
              size="small"
              sx={{
                ...compactButton,
                minWidth: label === "Top" ? 28 : 30,
                px: 0.5,
                color: view === value ? themeColors.accent : themeColors.text,
              }}
              onClick={() => applyViewPreset(value)}
              aria-label={`View ${value}`}
              title={`Set 3D view to ${description}`}
            >
              {label}
            </Button>
          ))}
          <Button
            size="small"
            sx={{ ...compactButton, minWidth: 26, px: 0.5, fontSize: 13 }}
            onClick={() => rollVolumeView(1)}
            aria-label="Roll 3D camera view counterclockwise 90 degrees"
            title="Roll counterclockwise 90 degrees"
          >
            ↺90
          </Button>
          <Button
            size="small"
            sx={{ ...compactButton, minWidth: 26, px: 0.5, fontSize: 13 }}
            onClick={() => rollVolumeView(-1)}
            aria-label="Roll 3D camera view clockwise 90 degrees"
            title="Roll clockwise 90 degrees"
          >
            ↻90
          </Button>
          <Box sx={{ width: 6 }} />
          <Stack direction="row" spacing={0} sx={{ alignItems: "center", flexShrink: 0 }}>
            <IconButton
              size="small"
              onClick={() => setTurntableReverse((r) => !r)}
              sx={{ color: turntableReverse ? themeColors.accent : themeColors.textMuted, p: 0.25 }}
              aria-label={turntableReverse ? "Turntable reverse" : "Turntable forward"}
              title={turntableReverse ? "Direction: reverse" : "Direction: forward"}
            >
              <FastRewindIcon sx={{ fontSize: 16, transform: turntableReverse ? "none" : "scaleX(-1)" }} />
            </IconButton>
            <IconButton
              size="small"
              onClick={() => setTurntable(!turntable)}
              sx={{ color: themeColors.accent, p: 0.25 }}
              aria-label={turntable ? "Pause turntable" : "Play turntable"}
              title={turntable ? "Pause turntable (Space)" : "Play turntable (Space)"}
            >
              {turntable ? <PauseIcon sx={{ fontSize: 18 }} /> : <PlayArrowIcon sx={{ fontSize: 18 }} />}
            </IconButton>
            <IconButton
              size="small"
              onClick={() => {
                setTurntable(false);
                handleResetView();
              }}
              sx={{ color: themeColors.textMuted, p: 0.25 }}
              aria-label="Stop turntable and reset view"
              title="Stop & reset view"
            >
              <StopIcon sx={{ fontSize: 15 }} />
            </IconButton>
          </Stack>
          <Select
            size="small"
            value={String(turntableSpeed || 1)}
            onChange={(e) => setTurntableSpeed(Number(e.target.value))}
            aria-label="Turntable speed"
            MenuProps={themedMenuProps}
            sx={{ ...denseSelect, minWidth: 46 }}
          >
            {TURNTABLE_SPEEDS.map((sp) => (
              <MenuItem key={sp} value={String(sp)}>{sp}×</MenuItem>
            ))}
          </Select>
          {(localExportStatus || exportStatus || detectStatus) && (
            <Typography sx={{ fontSize: 10, fontFamily: "monospace", color: themeColors.textMuted }}>
              {localExportStatus || exportStatus || detectStatus}
            </Typography>
          )}
        </Box>
      )}

      {/* Control strips + height-matched Histogram — exact Show3DSlices layout */}
      {controlsVisible && (
        <Box sx={{ mt: `${SPACING.SM}px`, display: "flex", gap: `${SPACING.SM}px`, alignItems: "flex-start", width: "fit-content", maxWidth: "100%", flexWrap: "wrap", boxSizing: "border-box" }}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: `${SPACING.XS}px`, justifyContent: "flex-start", minWidth: 0, maxWidth: "100%" }}>
            {/* Row 1: Color, Diff (multi-panel), Advanced display settings */}
            <Box sx={{ ...panelControlRow, flexWrap: "wrap", maxWidth: "100%" }}>
              <Typography sx={controlLabel}>Color</Typography>
              <Select
                size="small"
                value={cmap}
                onChange={(e) => setCmap(e.target.value)}
                MenuProps={themedMenuProps}
                sx={{ ...denseSelect, minWidth: 68 }}
                inputProps={{ "aria-label": "Colormap" }}
              >
                {COLORMAP_NAMES.map((name) => (
                  <MenuItem key={name} value={name}>{name.charAt(0).toUpperCase() + name.slice(1)}</MenuItem>
                ))}
              </Select>
              {canDiff && (
                <Box sx={controlPair}>
                  <Typography sx={{ ...controlLabel, cursor: "pointer" }} onClick={() => setShowDiff(!showDiff)}>
                    Diff
                  </Typography>
                  <Switch
                    size="small"
                    checked={Boolean(showDiff)}
                    onChange={(e) => setShowDiff(e.target.checked)}
                    sx={switchStyles.small}
                    slotProps={switchInputSlot("Toggle 3D diff panel")}
                  />
                </Box>
              )}
              <Button
                size="small"
                onClick={(e) => setAdvancedAnchor(e.currentTarget)}
                aria-label="Advanced display settings"
                aria-haspopup="dialog"
                aria-expanded={Boolean(advancedAnchor)}
                sx={{
                  ...compactButton,
                  color: Boolean(advancedAnchor) || showColorbar || showAxes ? themeColors.accent : themeColors.textMuted,
                }}
              >
                Advanced
              </Button>
              <Popover
                open={Boolean(advancedAnchor)}
                anchorEl={advancedAnchor}
                onClose={() => setAdvancedAnchor(null)}
                anchorOrigin={{ vertical: "top", horizontal: "left" }}
                transformOrigin={{ vertical: "bottom", horizontal: "left" }}
                slotProps={{
                  paper: {
                    sx: {
                      borderRadius: 0,
                      p: 1.25,
                      width: 210,
                      maxWidth: "92vw",
                      bgcolor: themeColors.controlBg,
                      color: themeColors.text,
                      border: `1px solid ${themeColors.border}`,
                    },
                  },
                }}
              >
                <Box sx={{ display: "flex", flexDirection: "column", gap: 0.5 }}>
                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 1 }}>
                    <Typography sx={controlLabel}>Colorbar</Typography>
                    <Switch
                      size="small"
                      checked={Boolean(showColorbar)}
                      onChange={(e) => setShowColorbar(e.target.checked)}
                      sx={switchStyles.small}
                      slotProps={switchInputSlot("Toggle panel colorbar")}
                    />
                  </Box>
                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 1 }}>
                    <Typography sx={controlLabel}>Axes</Typography>
                    <Switch
                      size="small"
                      checked={Boolean(showAxes)}
                      onChange={(e) => setShowAxes(e.target.checked)}
                      sx={switchStyles.small}
                      slotProps={switchInputSlot("Toggle 3D axes triad")}
                    />
                  </Box>
                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 1 }}>
                    <Typography sx={controlLabel}>Box</Typography>
                    <Switch
                      size="small"
                      checked={Boolean(showClipBox)}
                      onChange={(e) => setShowClipBox(e.target.checked)}
                      sx={switchStyles.small}
                      slotProps={switchInputSlot("Toggle 3D clip box wireframe")}
                    />
                  </Box>
                  {totalMarkersCount > 0 && (
                    <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 1 }}>
                      <Typography sx={controlLabel}>Markers</Typography>
                      <Switch
                        size="small"
                        checked={Boolean(showMarkers)}
                        onChange={(e) => setShowMarkers(e.target.checked)}
                        sx={switchStyles.small}
                        slotProps={switchInputSlot("Toggle 3D markers")}
                      />
                    </Box>
                  )}
                </Box>
              </Popover>
            </Box>

            {/* Row 2: Z stretch, Flip, Log, Auto, Clip */}
            <Box sx={{ ...panelControlRow, flexWrap: "wrap", maxWidth: "100%" }}>
              <Box sx={controlPair}>
                <Typography sx={controlLabel}>Z stretch</Typography>
                <LiveNumberSlider
                  value={sliceStretch}
                  min={0.02}
                  max={20}
                  step={0.02}
                  ariaLabel="Physical Z slice stretch"
                  sx={{ ...sliderStyles.small, width: 72, "& .MuiSlider-valueLabel": { fontSize: 10, padding: "2px 4px", borderRadius: 0 } }}
                  onLiveChange={(val) => {
                    liveParamsRef.current.sliceStretch = val;
                    scheduleRender(true);
                  }}
                  onCommit={(val) => {
                    liveParamsRef.current.sliceStretch = val;
                    setSliceStretch(val);
                    scheduleRender(false);
                  }}
                />
              </Box>
              <Box sx={controlPair}>
                <Typography
                  sx={{ ...controlLabel, cursor: "pointer" }}
                  onClick={() => setFlip(!flip)}
                >
                  Flip
                </Typography>
                <Switch
                  size="small"
                  checked={Boolean(flip)}
                  onChange={(e) => setFlip(e.target.checked)}
                  sx={switchStyles.small}
                  slotProps={switchInputSlot("Flip contrast polarity")}
                />
              </Box>
              <Box sx={controlPair}>
                <Typography sx={controlLabel}>Log</Typography>
                <Switch
                  size="small"
                  checked={Boolean(logScale)}
                  onChange={(e) => setLogScale(e.target.checked)}
                  sx={switchStyles.small}
                  slotProps={switchInputSlot("Toggle log scale")}
                />
              </Box>
              <Box sx={controlPair}>
                <Typography sx={controlLabel}>Auto</Typography>
                <Switch
                  size="small"
                  checked={Boolean(autoContrast)}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setAutoContrast(next);
                    if (next) {
                      setTraitVmin(null);
                      setTraitVmax(null);
                      setImageVminPct(0);
                      setImageVmaxPct(100);
                    }
                  }}
                  sx={switchStyles.small}
                  slotProps={switchInputSlot("Toggle auto contrast")}
                />
              </Box>
              <Button
                size="small"
                sx={{ ...compactButton, color: clipPanelOpen || isClipped ? themeColors.accent : themeColors.textMuted }}
                onClick={() => setClipPanelOpen((v) => !v)}
                aria-expanded={clipPanelOpen}
              >
                Clip
              </Button>
              <Button
                size="small"
                onClick={(e) => setAtomsAnchor(e.currentTarget)}
                aria-label="Atom detection and markers menu"
                aria-haspopup="dialog"
                sx={{
                  ...compactButton,
                  color: totalMarkersCount > 0 && showMarkers ? themeColors.accent : themeColors.textMuted,
                }}
              >
                {autoCount > 0 ? `Atoms (${autoCount})` : totalMarkersCount > 0 ? `Markers (${totalMarkersCount})` : "Atoms"}
              </Button>
              <Popover
                open={Boolean(atomsAnchor)}
                anchorEl={atomsAnchor}
                onClose={() => setAtomsAnchor(null)}
                anchorOrigin={{ vertical: "top", horizontal: "left" }}
                transformOrigin={{ vertical: "bottom", horizontal: "left" }}
                slotProps={{
                  paper: {
                    sx: {
                      borderRadius: 0,
                      p: 1.25,
                      width: 260,
                      maxWidth: "92vw",
                      bgcolor: themeColors.controlBg,
                      color: themeColors.text,
                      border: `1px solid ${themeColors.border}`,
                    },
                  },
                }}
              >
                <Box sx={{ display: "flex", flexDirection: "column", gap: 0.75 }}>
                  <Typography sx={{ fontSize: 10.5, fontWeight: "bold", color: themeColors.accent }}>
                    3D Atom & Peak Detection
                  </Typography>
                  <Box sx={{ display: "flex", gap: 0.5 }}>
                    <Button
                      size="small"
                      onClick={runAutoAtomDetect}
                      aria-label="Run auto atom detection"
                      sx={{
                        ...compactButton,
                        flex: 1,
                        bgcolor: themeColors.accent,
                        color: themeInfo.theme === "dark" ? "#000" : "#fff",
                        "&:hover": { bgcolor: themeColors.accent },
                      }}
                    >
                      Auto Detect Atoms
                    </Button>
                    <Button
                      size="small"
                      onClick={runAutoVacuumFloor}
                      aria-label="Auto tune vacuum floor"
                      sx={{ ...compactButton, border: `1px solid ${themeColors.border}`, color: themeColors.text }}
                    >
                      Auto Floor
                    </Button>
                  </Box>
                  {detectStatus && (
                    <Typography sx={{ fontSize: 10, fontFamily: "monospace", color: themeColors.textMuted }}>
                      {detectStatus}
                    </Typography>
                  )}

                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 1 }}>
                    <Typography sx={controlLabel}>Method</Typography>
                    <Select
                      size="small"
                      value={detectMode}
                      onChange={(e) => setDetectMode(e.target.value as AtomDetectMode)}
                      aria-label="Atom detection method"
                      MenuProps={themedMenuProps}
                      sx={denseSelect}
                    >
                      <MenuItem value="contrast">Contrast + DoG</MenuItem>
                      <MenuItem value="quantile">Quantile (seed_peaks)</MenuItem>
                    </Select>
                  </Box>

                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 1 }}>
                    <Typography sx={controlLabel}>Polarity</Typography>
                    <Select
                      size="small"
                      value={detectPolarity}
                      onChange={(e) => setDetectPolarity(e.target.value as "auto" | AtomDetectPolarity)}
                      aria-label="Atom polarity"
                      MenuProps={themedMenuProps}
                      sx={denseSelect}
                    >
                      <MenuItem value="auto">Auto ({flip ? "Dark" : "Bright"})</MenuItem>
                      <MenuItem value="bright">Bright peaks</MenuItem>
                      <MenuItem value="dark">Dark troughs</MenuItem>
                    </Select>
                  </Box>

                  <Box>
                    <Box sx={{ display: "flex", justifyContent: "space-between" }}>
                      <Typography sx={controlLabel}>Sensitivity</Typography>
                      <Typography sx={{ fontSize: 10, fontFamily: "monospace" }}>{Math.round(detectSensitivity * 100)}%</Typography>
                    </Box>
                    <Slider
                      size="small"
                      value={detectSensitivity}
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      sx={sliderStyles.small}
                      onChange={(_, v) => setDetectSensitivity(v as number)}
                      aria-label="Atom detection sensitivity"
                    />
                  </Box>

                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <Typography sx={controlLabel}>Auto NN spacing</Typography>
                    <Switch
                      size="small"
                      checked={detectAutoSpacing}
                      onChange={(e) => setDetectAutoSpacing(e.target.checked)}
                      sx={switchStyles.small}
                      slotProps={switchInputSlot("Toggle automatic minimum spacing")}
                    />
                  </Box>
                  {!detectAutoSpacing && (
                    <Box>
                      <Box sx={{ display: "flex", justifyContent: "space-between" }}>
                        <Typography sx={controlLabel}>Min spacing (vx)</Typography>
                        <Typography sx={{ fontSize: 10, fontFamily: "monospace" }}>{detectMinSpacing.toFixed(1)}</Typography>
                      </Box>
                      <Slider
                        size="small"
                        value={detectMinSpacing}
                        min={1.5}
                        max={15}
                        step={0.5}
                        sx={sliderStyles.small}
                        onChange={(_, v) => setDetectMinSpacing(v as number)}
                        aria-label="Minimum atom spacing in voxels"
                      />
                    </Box>
                  )}

                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <Typography sx={controlLabel}>Classify species color</Typography>
                    <Switch
                      size="small"
                      checked={detectClassifySpecies}
                      onChange={(e) => setDetectClassifySpecies(e.target.checked)}
                      sx={switchStyles.small}
                      slotProps={switchInputSlot("Color detected atoms by intensity species")}
                    />
                  </Box>

                  <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <Typography sx={controlLabel}>Show 3D markers</Typography>
                    <Switch
                      size="small"
                      checked={Boolean(showMarkers)}
                      onChange={(e) => setShowMarkers(e.target.checked)}
                      sx={switchStyles.small}
                      slotProps={switchInputSlot("Toggle 3D markers visibility")}
                    />
                  </Box>

                  <Box sx={{ display: "flex", gap: 0.5, pt: 0.25 }}>
                    <Button
                      size="small"
                      disabled={autoCount === 0}
                      onClick={handleClearAutoMarkers}
                      aria-label="Clear auto detected atoms"
                      sx={{ ...compactButton, flex: 1, border: `1px solid ${themeColors.border}`, color: themeColors.text }}
                    >
                      Clear Auto
                    </Button>
                    <Button
                      size="small"
                      disabled={totalMarkersCount === 0}
                      onClick={handleExportCsvMarkers}
                      aria-label="Export 3D atom coordinates CSV"
                      sx={{ ...compactButton, flex: 1, border: `1px solid ${themeColors.border}`, color: themeColors.text }}
                    >
                      CSV
                    </Button>
                  </Box>
                </Box>
              </Popover>
            </Box>
          </Box>

          {/* Height-matched Histogram right next to Row 1 + Row 2 */}
          <Histogram
            data={dataStats.sampleF32}
            vminPct={imageVminPct}
            vmaxPct={imageVmaxPct}
            dataMin={boundsMin}
            dataMax={boundsMax}
            theme={themeInfo.theme}
            width={histogramW}
            height={histogramH}
            onRangePreview={(lo, hi) => {
              liveParamsRef.current.vminPct = lo;
              liveParamsRef.current.vmaxPct = hi;
              scheduleRender(true);
            }}
            onRangeChange={(lo, hi) => {
              liveParamsRef.current.vminPct = lo;
              liveParamsRef.current.vmaxPct = hi;
              setImageVminPct(lo);
              setImageVmaxPct(hi);
              scheduleRender(false);
            }}
            onRangeCommit={(lo, hi) => {
              setTraitVmin(null);
              setTraitVmax(null);
              setAutoContrast(false);
              setImageVminPct(lo);
              setImageVmaxPct(hi);
              scheduleRender(false);
            }}
          />
        </Box>
      )}

      {/* Diff strip — shown only when 3D Diff is enabled */}
      {controlsVisible && diffActive && diffResult && (
        <Box sx={{ ...panelControlRow, mt: `${SPACING.XS}px`, flexWrap: "wrap", maxWidth: "100%" }}>
          <Box sx={controlPair}>
            <Typography sx={controlLabel}>Diff</Typography>
            <ToggleButtonGroup
              size="small"
              exclusive
              value={resolvedDiffMode}
              onChange={(_, next) => { if (next) setDiffMode(next as VolumeDiffMode); }}
              aria-label="3D diff mode"
              sx={{ height: 18, "& .MuiToggleButtonGroup-grouped": { m: 0 } }}
            >
              <ToggleButton value="signed" aria-label="Signed difference B minus A" sx={planeToggleButtonSx}>
                Signed
              </ToggleButton>
              <ToggleButton value="abs" aria-label="Absolute difference magnitude" sx={planeToggleButtonSx}>
                |B−A|
              </ToggleButton>
            </ToggleButtonGroup>
          </Box>
          {resolvedDiffMode === "signed" && (
            <Box sx={controlPair}>
              <Typography sx={controlLabel}>Diff cmap</Typography>
              <Select
                size="small"
                value={effectiveDiffCmap}
                onChange={(e) => setDiffCmap(e.target.value)}
                MenuProps={themedMenuProps}
                sx={{ ...denseSelect, minWidth: 74 }}
                inputProps={{ "aria-label": "Diff colormap" }}
              >
                {DIFF_COLORMAPS.map((name) => (
                  <MenuItem key={name} value={name}>{name}</MenuItem>
                ))}
                {!DIFF_COLORMAPS.includes(effectiveDiffCmap as typeof DIFF_COLORMAPS[number]) && (
                  <MenuItem value={effectiveDiffCmap}>{effectiveDiffCmap}</MenuItem>
                )}
              </Select>
            </Box>
          )}
          {visiblePanelIndices.length > 2 && (
            <>
              <Box sx={controlPair}>
                <Typography sx={controlLabel}>A</Typography>
                <Select
                  size="small"
                  value={diffIdxA}
                  onChange={(e) => setDiffPanels([Number(e.target.value), diffIdxB])}
                  MenuProps={themedMenuProps}
                  sx={{ ...denseSelect, minWidth: 70 }}
                  inputProps={{ "aria-label": "Diff reference panel A" }}
                >
                  {visiblePanelIndices.map((idx) => (
                    <MenuItem key={idx} value={idx}>{panelTitles?.[idx] || `Panel ${idx + 1}`}</MenuItem>
                  ))}
                </Select>
              </Box>
              <Box sx={controlPair}>
                <Typography sx={controlLabel}>B</Typography>
                <Select
                  size="small"
                  value={diffIdxB}
                  onChange={(e) => setDiffPanels([diffIdxA, Number(e.target.value)])}
                  MenuProps={themedMenuProps}
                  sx={{ ...denseSelect, minWidth: 70 }}
                  inputProps={{ "aria-label": "Diff comparison panel B" }}
                >
                  {visiblePanelIndices.map((idx) => (
                    <MenuItem key={idx} value={idx}>{panelTitles?.[idx] || `Panel ${idx + 1}`}</MenuItem>
                  ))}
                </Select>
              </Box>
            </>
          )}
          <Typography sx={{ fontSize: 10, fontFamily: "monospace", color: themeColors.textMuted }}>
            RMSE {formatNumber(diffResult.rmse, 4)} · MAE {formatNumber(diffResult.mae, 4)} · r={diffResult.pearsonR.toFixed(4)}
          </Typography>
        </Box>
      )}

      {/* Row 3: 3D Clip Box Strip — single sharp control row matching Show3DSlices */}
      {controlsVisible && clipPanelOpen && (
        <Box sx={{ ...panelControlRow, mt: `${SPACING.XS}px`, flexWrap: "wrap", maxWidth: "100%" }}>
          {[
            { key: "z", label: labels[0] || "slice", total: numSlices, val: liveClipZ, setLive: setLiveClipZ, commit: setClipZ, axisIdx: 0 as const, aria: "Clip Z slice range" },
            { key: "row", label: labels[1] || "row", total: numRows, val: liveClipRow, setLive: setLiveClipRow, commit: setClipRow, axisIdx: 1 as const, aria: "Clip Row range" },
            { key: "col", label: labels[2] || "col", total: numCols, val: liveClipCol, setLive: setLiveClipCol, commit: setClipCol, axisIdx: 2 as const, aria: "Clip Col range" },
          ].map((axis) => {
            const i0 = Math.max(0, Math.min(axis.total - 1, Math.floor(axis.val[0] * axis.total)));
            const i1 = Math.max(i0 + 1, Math.min(axis.total, Math.ceil(axis.val[1] * axis.total)));
            const step = 1 / Math.max(4, axis.total);
            return (
              <Box key={axis.key} sx={controlPair}>
                <Typography sx={controlLabel}>{axis.label}</Typography>
                <Slider
                  size="small"
                  value={axis.val}
                  min={0}
                  max={1}
                  step={step}
                  disableSwap
                  sx={activeClipRangeSliderSx}
                  aria-label={axis.aria}
                  onChange={(_, v) => {
                    const next = v as [number, number];
                    axis.setLive(next);
                    liveParamsRef.current.clipMin[axis.axisIdx] = next[0];
                    liveParamsRef.current.clipMax[axis.axisIdx] = next[1];
                    scheduleRender(true);
                  }}
                  onChangeCommitted={(_, v) => {
                    const next = v as [number, number];
                    axis.setLive(next);
                    liveParamsRef.current.clipMin[axis.axisIdx] = next[0];
                    liveParamsRef.current.clipMax[axis.axisIdx] = next[1];
                    axis.commit([next[0], next[1]]);
                    scheduleRender(false);
                  }}
                />
                <Typography sx={{ fontSize: 10, fontFamily: "monospace", color: themeColors.textMuted }}>
                  {i0}–{i1}/{axis.total}
                </Typography>
              </Box>
            );
          })}
          <Button
            size="small"
            disabled={!isClipped}
            onClick={handleResetClip}
            aria-label="Reset 3D clip box"
            sx={{ ...compactButton, color: themeColors.accent }}
          >
            Reset
          </Button>
        </Box>
      )}
    </Box>
  );
}

const render = createRender(remountOnGPULoss(Show3DVolume));
export default { render };
