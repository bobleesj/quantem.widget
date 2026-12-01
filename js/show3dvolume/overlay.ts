/**
 * HiDPI 2D overlay rendering for Show3DVolume: projected 3D point markers,
 * 3D clip-box wireframe, orientation axes triad, and multi-panel composite export.
 */
import { type CameraState, projectVolumePoint } from "../show3dslices/webgpu-volume";
import { COLORMAPS } from "../display/colormaps";
import { formatNumber } from "../format";
import type { VolumeMarker } from "./atomDetect";

export interface OverlayDrawOptions {
  volumeShape: readonly [number, number, number];
  aspectRatio: readonly [number, number, number];
  camera: CameraState;
  orthographic: boolean;
  clipMin: readonly [number, number, number];
  clipMax: readonly [number, number, number];
  showClipBox: boolean;
  showAxes: boolean;
  showMarkers: boolean;
  markerSize: number;
  markers: readonly VolumeMarker[];
  panelIndex: number;
  hoveredMarkerIndex?: number | null;
  darkTheme: boolean;
  dimLabels?: readonly string[];
  showColorbar?: boolean;
  cmapName?: string;
  colorbarMin?: number;
  colorbarMax?: number;
}

export interface ProjectedMarker {
  marker: VolumeMarker;
  markerIndex: number;
  x: number;
  y: number;
  depth: number;
  radius: number;
}

function isInsideClipBox(
  marker: VolumeMarker,
  volumeShape: readonly [number, number, number],
  clipMin: readonly [number, number, number],
  clipMax: readonly [number, number, number],
): boolean {
  const [nS, nR, nC] = volumeShape;
  const ns = (marker.slice + 0.5) / Math.max(1, nS);
  const nr = (marker.row + 0.5) / Math.max(1, nR);
  const nc = (marker.col + 0.5) / Math.max(1, nC);
  const eps = 1e-3;
  return (
    ns >= clipMin[0] - eps && ns <= clipMax[0] + eps &&
    nr >= clipMin[1] - eps && nr <= clipMax[1] + eps &&
    nc >= clipMin[2] - eps && nc <= clipMax[2] + eps
  );
}

/** Return visible panel markers projected into CSS pixels and sorted far-to-near. */
export function projectPanelMarkers(
  markers: readonly VolumeMarker[],
  panelIndex: number,
  volumeShape: readonly [number, number, number],
  aspectRatio: readonly [number, number, number],
  camera: CameraState,
  widthCss: number,
  heightCss: number,
  orthographic: boolean,
  clipMin: readonly [number, number, number],
  clipMax: readonly [number, number, number],
  baseRadius: number,
): ProjectedMarker[] {
  const projected: ProjectedMarker[] = [];
  for (let i = 0; i < markers.length; i++) {
    const marker = markers[i];
    if (marker.panel !== undefined && marker.panel !== null && marker.panel !== panelIndex) continue;
    if (!isInsideClipBox(marker, volumeShape, clipMin, clipMax)) continue;
    const p = projectVolumePoint(
      marker.slice,
      marker.row,
      marker.col,
      volumeShape,
      aspectRatio,
      camera,
      widthCss,
      heightCss,
      orthographic,
    );
    if (!p.visible) continue;
    projected.push({
      marker,
      markerIndex: i,
      x: p.x,
      y: p.y,
      depth: p.depth,
      radius: marker.radius ?? baseRadius,
    });
  }
  projected.sort((a, b) => b.depth - a.depth);
  return projected;
}

const BOX_EDGES: readonly [number, number][] = [
  [0, 1], [1, 3], [3, 2], [2, 0],
  [4, 5], [5, 7], [7, 6], [6, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

function drawClipWireframe(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
): void {
  const [nS, nR, nC] = opts.volumeShape;
  const [s0, r0, c0] = opts.clipMin;
  const [s1, r1, c1] = opts.clipMax;
  const isClipped = s0 > 0.001 || s1 < 0.999 || r0 > 0.001 || r1 < 0.999 || c0 > 0.001 || c1 < 0.999;
  if (!opts.showClipBox && !isClipped) return;

  const corners: { x: number; y: number; visible: boolean }[] = [];
  for (const zs of [s0 * nS - 0.5, s1 * nS - 0.5]) {
    for (const yr of [r0 * nR - 0.5, r1 * nR - 0.5]) {
      for (const xc of [c0 * nC - 0.5, c1 * nC - 0.5]) {
        corners.push(
          projectVolumePoint(zs, yr, xc, opts.volumeShape, opts.aspectRatio, opts.camera, widthCss, heightCss, opts.orthographic),
        );
      }
    }
  }
  ctx.save();
  ctx.strokeStyle = isClipped
    ? (opts.darkTheme ? "rgba(102, 217, 255, 0.55)" : "rgba(0, 102, 204, 0.55)")
    : (opts.darkTheme ? "rgba(255, 255, 255, 0.16)" : "rgba(0, 0, 0, 0.18)");
  ctx.lineWidth = isClipped ? 1.2 : 0.9;
  ctx.setLineDash(isClipped ? [4, 3] : []);
  ctx.beginPath();
  for (const [a, b] of BOX_EDGES) {
    const pa = corners[a];
    const pb = corners[b];
    if (!pa || !pb) continue;
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
  }
  ctx.stroke();
  ctx.restore();
}

function drawOrientationTriad(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
): void {
  if (!opts.showAxes || widthCss < 90 || heightCss < 90) return;
  const [nS, nR, nC] = opts.volumeShape;
  const centerS = (nS - 1) * 0.5;
  const centerR = (nR - 1) * 0.5;
  const centerC = (nC - 1) * 0.5;
  const p0 = projectVolumePoint(centerS, centerR, centerC, opts.volumeShape, opts.aspectRatio, opts.camera, widthCss, heightCss, opts.orthographic);
  const px = projectVolumePoint(centerS, centerR, centerC + nC * 0.35, opts.volumeShape, opts.aspectRatio, opts.camera, widthCss, heightCss, opts.orthographic);
  const py = projectVolumePoint(centerS, centerR + nR * 0.35, centerC, opts.volumeShape, opts.aspectRatio, opts.camera, widthCss, heightCss, opts.orthographic);
  const pz = projectVolumePoint(centerS + nS * 0.35, centerR, centerC, opts.volumeShape, opts.aspectRatio, opts.camera, widthCss, heightCss, opts.orthographic);

  const originX = 28;
  const originY = heightCss - 26;
  const len = 18;
  const labels = opts.dimLabels ?? ["slice", "row", "col"];
  const axes = [
    { dx: px.x - p0.x, dy: px.y - p0.y, color: "#ff5c7a", name: (labels[2] || "C")[0].toUpperCase() },
    { dx: py.x - p0.x, dy: py.y - p0.y, color: "#5ce67d", name: (labels[1] || "R")[0].toUpperCase() },
    { dx: pz.x - p0.x, dy: pz.y - p0.y, color: "#4db8ff", name: (labels[0] || "Z")[0].toUpperCase() },
  ];

  ctx.save();
  ctx.font = "bold 9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const ax of axes) {
    const mag = Math.hypot(ax.dx, ax.dy);
    const ux = mag > 1e-4 ? ax.dx / mag : 0;
    const uy = mag > 1e-4 ? ax.dy / mag : 0;
    const tipX = originX + ux * len;
    const tipY = originY + uy * len;
    ctx.strokeStyle = ax.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(originX, originY);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
    ctx.fillStyle = ax.color;
    ctx.fillText(ax.name, originX + ux * (len + 7), originY + uy * (len + 7));
  }
  ctx.restore();
}

function drawCanvasColorbar(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
): void {
  if (!opts.showColorbar || widthCss < 120 || heightCss < 90) return;
  const lut = COLORMAPS[opts.cmapName || "plasma"] ?? COLORMAPS.plasma;
  const barW = Math.min(84, Math.max(48, Math.round(widthCss * 0.24)));
  const barH = 7;
  const padRight = 10;
  const padBottom = 18;
  const x0 = widthCss - padRight - barW;
  const y0 = heightCss - padBottom - barH;

  ctx.save();
  // Crisp horizontal gradient matching LUT
  const steps = Math.min(barW, 64);
  for (let i = 0; i < steps; i++) {
    const t = i / Math.max(1, steps - 1);
    const idx = Math.min(255, Math.max(0, Math.round(t * 255)));
    ctx.fillStyle = `rgb(${lut[idx * 3]},${lut[idx * 3 + 1]},${lut[idx * 3 + 2]})`;
    const sx = x0 + (i / steps) * barW;
    const sw = Math.ceil(barW / steps) + 0.5;
    ctx.fillRect(sx, y0, sw, barH);
  }
  ctx.strokeStyle = opts.darkTheme ? "rgba(255,255,255,0.45)" : "rgba(0,0,0,0.45)";
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, barW - 1, barH - 1);

  const minLabel = formatNumber(opts.colorbarMin ?? 0, 2);
  const maxLabel = formatNumber(opts.colorbarMax ?? 1, 2);
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textBaseline = "top";
  const labelY = y0 + barH + 3;
  const textFill = opts.darkTheme ? "#e0e0e0" : "#1e1e1e";
  const haloFill = opts.darkTheme ? "rgba(0,0,0,0.7)" : "rgba(255,255,255,0.8)";

  ctx.textAlign = "left";
  ctx.fillStyle = haloFill;
  ctx.fillText(minLabel, x0 + 1, labelY + 1);
  ctx.fillStyle = textFill;
  ctx.fillText(minLabel, x0, labelY);

  ctx.textAlign = "right";
  ctx.fillStyle = haloFill;
  ctx.fillText(maxLabel, x0 + barW + 1, labelY + 1);
  ctx.fillStyle = textFill;
  ctx.fillText(maxLabel, x0 + barW, labelY);
  ctx.restore();
}

export function drawVolumeOverlay(
  canvas: HTMLCanvasElement | null,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
): ProjectedMarker[] {
  if (!canvas || widthCss <= 0 || heightCss <= 0) return [];
  const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
  const backingW = Math.max(1, Math.round(widthCss * dpr));
  const backingH = Math.max(1, Math.round(heightCss * dpr));
  if (canvas.width !== backingW) canvas.width = backingW;
  if (canvas.height !== backingH) canvas.height = backingH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return [];

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, widthCss, heightCss);

  drawClipWireframe(ctx, widthCss, heightCss, opts);
  drawOrientationTriad(ctx, widthCss, heightCss, opts);
  drawCanvasColorbar(ctx, widthCss, heightCss, opts);

  if (!opts.showMarkers || opts.markers.length === 0) return [];
  const projected = projectPanelMarkers(
    opts.markers,
    opts.panelIndex,
    opts.volumeShape,
    opts.aspectRatio,
    opts.camera,
    widthCss,
    heightCss,
    opts.orthographic,
    opts.clipMin,
    opts.clipMax,
    opts.markerSize,
  );

  ctx.save();
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const pm of projected) {
    const hovered = opts.hoveredMarkerIndex === pm.markerIndex;
    const r = hovered ? pm.radius + 2.2 : pm.radius;
    const stroke = pm.marker.color || "#ffd166";
    ctx.beginPath();
    ctx.arc(pm.x, pm.y, r, 0, Math.PI * 2);
    ctx.fillStyle = stroke;
    ctx.globalAlpha = hovered ? 0.55 : 0.32;
    ctx.fill();
    ctx.globalAlpha = hovered ? 1.0 : 0.85;
    ctx.lineWidth = hovered ? 2.0 : 1.2;
    ctx.strokeStyle = hovered ? "#ffffff" : stroke;
    ctx.stroke();

    if (pm.marker.label) {
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
      ctx.fillText(pm.marker.label, pm.x + r + 4, pm.y + 1);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(pm.marker.label, pm.x + r + 3, pm.y);
    }
  }
  ctx.restore();
  return projected;
}

/** Paint a horizontal colormap bar onto a small canvas for Show3DVolume panel legends. */
export function paintColorbarCanvas(canvas: HTMLCanvasElement | null, cmapName: string): void {
  if (!canvas) return;
  const lut = COLORMAPS[cmapName] ?? COLORMAPS.plasma;
  const w = canvas.width;
  const h = canvas.height;
  if (w <= 0 || h <= 0) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(w, h);
  for (let x = 0; x < w; x++) {
    const idx = Math.min(255, Math.max(0, Math.round((x / Math.max(1, w - 1)) * 255)));
    const r = lut[idx * 3 + 0];
    const g = lut[idx * 3 + 1];
    const b = lut[idx * 3 + 2];
    for (let y = 0; y < h; y++) {
      const off = (y * w + x) * 4;
      img.data[off + 0] = r;
      img.data[off + 1] = g;
      img.data[off + 2] = b;
      img.data[off + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export interface CompositePanelCapture {
  title: string;
  rgba: { width: number; height: number; data: Uint8ClampedArray };
  overlayOpts: OverlayDrawOptions;
}

/**
 * Render one composite 2D frame containing one or more WebGPU volume captures,
 * crisp projected overlays/markers, and optional panel titles.
 */
export function renderCompositeExportCanvas(
  panels: readonly CompositePanelCapture[],
  bgCss: string,
  textCss: string,
  targetCanvas?: HTMLCanvasElement,
): HTMLCanvasElement {
  const count = Math.max(1, panels.length);
  const cols = count <= 1 ? 1 : count <= 4 ? count : Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / cols);
  const cellW = Math.max(1, panels[0]?.rgba.width ?? 512);
  const cellH = Math.max(1, panels[0]?.rgba.height ?? 512);
  const hasAnyTitle = panels.some((p) => p.title.length > 0);
  const titleH = hasAnyTitle ? 26 : 0;
  const gap = count > 1 ? 8 : 0;
  const totalW = cols * cellW + Math.max(0, cols - 1) * gap;
  const totalH = rows * (cellH + titleH) + Math.max(0, rows - 1) * gap;

  const out = targetCanvas ?? document.createElement("canvas");
  if (out.width !== totalW) out.width = totalW;
  if (out.height !== totalH) out.height = totalH;
  const ctx = out.getContext("2d");
  if (!ctx) return out;

  ctx.fillStyle = bgCss;
  ctx.fillRect(0, 0, totalW, totalH);

  const scratchVol = document.createElement("canvas");
  const scratchOverlay = document.createElement("canvas");

  panels.forEach((panel, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const ox = col * (cellW + gap);
    const oy = row * (cellH + titleH + gap);
    const pw = panel.rgba.width;
    const ph = panel.rgba.height;
    if (scratchVol.width !== pw) scratchVol.width = pw;
    if (scratchVol.height !== ph) scratchVol.height = ph;
    const vCtx = scratchVol.getContext("2d");
    if (vCtx) {
      const imgData = new ImageData(new Uint8ClampedArray(panel.rgba.data), pw, ph);
      vCtx.putImageData(imgData, 0, 0);
      ctx.drawImage(scratchVol, ox, oy + titleH, cellW, cellH);
    }

    // Draw overlay into a scratch canvas sized proportionally and blit onto panel tile
    if (scratchOverlay.width !== cellW) scratchOverlay.width = cellW;
    if (scratchOverlay.height !== cellH) scratchOverlay.height = cellH;
    const oCtx = scratchOverlay.getContext("2d");
    if (oCtx) {
      oCtx.setTransform(1, 0, 0, 1, 0, 0);
      oCtx.clearRect(0, 0, cellW, cellH);
      // Temporarily force DPR=1 semantics by drawing directly at cellW x cellH
      drawClipWireframe(oCtx, cellW, cellH, panel.overlayOpts);
      drawOrientationTriad(oCtx, cellW, cellH, panel.overlayOpts);
      drawCanvasColorbar(oCtx, cellW, cellH, panel.overlayOpts);
      if (panel.overlayOpts.showMarkers && panel.overlayOpts.markers.length > 0) {
        const projected = projectPanelMarkers(
          panel.overlayOpts.markers,
          panel.overlayOpts.panelIndex,
          panel.overlayOpts.volumeShape,
          panel.overlayOpts.aspectRatio,
          panel.overlayOpts.camera,
          cellW,
          cellH,
          panel.overlayOpts.orthographic,
          panel.overlayOpts.clipMin,
          panel.overlayOpts.clipMax,
          panel.overlayOpts.markerSize,
        );
        for (const pm of projected) {
          oCtx.beginPath();
          oCtx.arc(pm.x, pm.y, pm.radius, 0, Math.PI * 2);
          oCtx.fillStyle = pm.marker.color || "#ffd166";
          oCtx.fill();
          oCtx.lineWidth = 1.25;
          oCtx.strokeStyle = "rgba(0, 0, 0, 0.82)";
          oCtx.stroke();
        }
      }
      ctx.drawImage(scratchOverlay, ox, oy + titleH, cellW, cellH);
    }

    if (panel.title) {
      ctx.fillStyle = textCss;
      ctx.font = "bold 14px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(panel.title, ox + 6, oy + titleH / 2);
    }
  });

  return out;
}
