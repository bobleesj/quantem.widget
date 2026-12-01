/**
 * HiDPI 2D overlay rendering for Show3DVolume: projected 3D point markers,
 * depth-cued clip-box wireframe, 3D orientation axes triad, orthographic Å/nm scale bar,
 * pinned inter-atomic distance measurement, and 0 px borderless multi-panel export.
 */
import { type CameraState, computeVolumeViewProj } from "../show3dslices/webgpu-volume";
import { formatScaleLabel, roundToNiceValue } from "../figure";
import { formatNumber } from "../format";
import { WIDGET_UI_FONT } from "../theme";
import type { VolumeMarker } from "./atomDetect";
import { getDiffColormapLut } from "./diff";

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
): void {
  const r = Math.max(0, Math.min(radius, w * 0.5, h * 0.5));
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.arcTo(x + w, y, x + w, y + r, r);
  ctx.lineTo(x + w, y + h - r);
  ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
  ctx.lineTo(x + r, y + h);
  ctx.arcTo(x, y + h, x, y + h - r, r);
  ctx.lineTo(x, y + r);
  ctx.arcTo(x, y, x + r, y, r);
  ctx.closePath();
}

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
  selectedMarkerIndices?: readonly number[];
  crosshairVoxel?: readonly [number, number, number] | null;
  darkTheme: boolean;
  dimLabels?: readonly string[];
  showColorbar?: boolean;
  cmapName?: string;
  colorbarMin?: number;
  colorbarMax?: number;
  voxelSizeA?: readonly number[];
  sliceStretch?: number;
  showScaleBar?: boolean;
}

export interface ProjectedMarker {
  marker: VolumeMarker;
  markerIndex: number;
  x: number;
  y: number;
  depth: number;
  radius: number;
}

interface ProjectedPoint {
  x: number;
  y: number;
  depth: number;
  visible: boolean;
}

function projectWorldWithMatrix(
  viewProj: Float32Array,
  wx: number,
  wy: number,
  wz: number,
  widthCss: number,
  heightCss: number,
): ProjectedPoint {
  const cx = viewProj[0] * wx + viewProj[4] * wy + viewProj[8] * wz + viewProj[12];
  const cy = viewProj[1] * wx + viewProj[5] * wy + viewProj[9] * wz + viewProj[13];
  const cz = viewProj[2] * wx + viewProj[6] * wy + viewProj[10] * wz + viewProj[14];
  const cw = viewProj[3] * wx + viewProj[7] * wy + viewProj[11] * wz + viewProj[15];
  if (cw <= 1e-5) {
    return { x: 0, y: 0, depth: 1, visible: false };
  }
  const ndcX = cx / cw;
  const ndcY = cy / cw;
  const ndcZ = cz / cw;
  const x = (ndcX * 0.5 + 0.5) * widthCss;
  const y = (0.5 - ndcY * 0.5) * heightCss;
  const visible = ndcZ >= -1.2 && ndcZ <= 1.2 && x >= -64 && x <= widthCss + 64 && y >= -64 && y <= heightCss + 64;
  return { x, y, depth: ndcZ, visible };
}

function projectVoxelWithMatrix(
  viewProj: Float32Array,
  slice: number,
  row: number,
  col: number,
  volumeShape: readonly [number, number, number],
  aspectRatio: readonly [number, number, number],
  widthCss: number,
  heightCss: number,
): ProjectedPoint {
  const [nS, nR, nC] = volumeShape;
  const texX = (col + 0.5) / Math.max(1, nC);
  const texY = (row + 0.5) / Math.max(1, nR);
  const texZ = (slice + 0.5) / Math.max(1, nS);
  const wx = (texX - 0.5) * aspectRatio[0];
  const wy = (texY - 0.5) * aspectRatio[1];
  const wz = (texZ - 0.5) * aspectRatio[2];
  return projectWorldWithMatrix(viewProj, wx, wy, wz, widthCss, heightCss);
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

function projectMarkersWithMatrix(
  viewProj: Float32Array,
  markers: readonly VolumeMarker[],
  panelIndex: number,
  volumeShape: readonly [number, number, number],
  aspectRatio: readonly [number, number, number],
  widthCss: number,
  heightCss: number,
  clipMin: readonly [number, number, number],
  clipMax: readonly [number, number, number],
  baseRadius: number,
): ProjectedMarker[] {
  const projected: ProjectedMarker[] = [];
  for (let i = 0; i < markers.length; i++) {
    const marker = markers[i];
    if (marker.panel !== undefined && marker.panel !== null && marker.panel !== panelIndex) continue;
    if (!isInsideClipBox(marker, volumeShape, clipMin, clipMax)) continue;
    const p = projectVoxelWithMatrix(viewProj, marker.slice, marker.row, marker.col, volumeShape, aspectRatio, widthCss, heightCss);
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
  if (widthCss <= 0 || heightCss <= 0) return [];
  const { viewProj } = computeVolumeViewProj(camera, widthCss / heightCss, orthographic);
  return projectMarkersWithMatrix(viewProj, markers, panelIndex, volumeShape, aspectRatio, widthCss, heightCss, clipMin, clipMax, baseRadius);
}

const BOX_EDGES: readonly [number, number][] = [
  [0, 1], [1, 3], [3, 2], [2, 0],
  [4, 5], [5, 7], [7, 6], [6, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

// Corner bit order in loop below: cIdx = szBit*4 + ryBit*2 + cxBit
function isCutEdge(
  a: number,
  b: number,
  cutFaces: { z0: boolean; z1: boolean; r0: boolean; r1: boolean; c0: boolean; c1: boolean },
): boolean {
  const az = (a >> 2) & 1;
  const bz = (b >> 2) & 1;
  const ar = (a >> 1) & 1;
  const br = (b >> 1) & 1;
  const ac = a & 1;
  const bc = b & 1;
  return (
    (cutFaces.z0 && az === 0 && bz === 0) ||
    (cutFaces.z1 && az === 1 && bz === 1) ||
    (cutFaces.r0 && ar === 0 && br === 0) ||
    (cutFaces.r1 && ar === 1 && br === 1) ||
    (cutFaces.c0 && ac === 0 && bc === 0) ||
    (cutFaces.c1 && ac === 1 && bc === 1)
  );
}

function drawClipWireframe(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
  viewProj: Float32Array,
): void {
  const [nS, nR, nC] = opts.volumeShape;
  const [s0, r0, c0] = opts.clipMin;
  const [s1, r1, c1] = opts.clipMax;
  const cutFaces = {
    z0: s0 > 0.001,
    z1: s1 < 0.999,
    r0: r0 > 0.001,
    r1: r1 < 0.999,
    c0: c0 > 0.001,
    c1: c1 < 0.999,
  };
  const isClipped = cutFaces.z0 || cutFaces.z1 || cutFaces.r0 || cutFaces.r1 || cutFaces.c0 || cutFaces.c1;
  if (!opts.showClipBox && !isClipped) return;

  const corners: ProjectedPoint[] = [];
  for (const zs of [s0 * nS - 0.5, s1 * nS - 0.5]) {
    for (const yr of [r0 * nR - 0.5, r1 * nR - 0.5]) {
      for (const xc of [c0 * nC - 0.5, c1 * nC - 0.5]) {
        corners.push(projectVoxelWithMatrix(viewProj, zs, yr, xc, opts.volumeShape, opts.aspectRatio, widthCss, heightCss));
      }
    }
  }

  const edges = BOX_EDGES.map(([a, b]) => {
    const pa = corners[a];
    const pb = corners[b];
    return {
      pa,
      pb,
      avgDepth: pa && pb ? 0.5 * (pa.depth + pb.depth) : 0,
      cut: isCutEdge(a, b, cutFaces),
    };
  }).sort((u, v) => v.avgDepth - u.avgDepth);

  const depths = edges.map((e) => e.avgDepth).sort((a, b) => a - b);
  const midDepth = depths[depths.length >> 1] ?? 0;

  ctx.save();
  for (const edge of edges) {
    if (!edge.pa || !edge.pb) continue;
    const front = edge.avgDepth <= midDepth;
    ctx.beginPath();
    if (edge.cut) {
      ctx.strokeStyle = front
        ? (opts.darkTheme ? "rgba(102, 217, 255, 0.78)" : "rgba(0, 102, 204, 0.78)")
        : (opts.darkTheme ? "rgba(102, 217, 255, 0.28)" : "rgba(0, 102, 204, 0.28)");
      ctx.lineWidth = front ? 1.25 : 0.85;
      ctx.setLineDash(front ? [4, 2.5] : [2.5, 3]);
    } else {
      ctx.strokeStyle = front
        ? (opts.darkTheme ? "rgba(255, 255, 255, 0.24)" : "rgba(0, 0, 0, 0.24)")
        : (opts.darkTheme ? "rgba(255, 255, 255, 0.08)" : "rgba(0, 0, 0, 0.08)");
      ctx.lineWidth = front ? 0.95 : 0.75;
      ctx.setLineDash(front ? [] : [2, 3]);
    }
    ctx.moveTo(edge.pa.x, edge.pa.y);
    ctx.lineTo(edge.pb.x, edge.pb.y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawOrientationTriad(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
  viewProj: Float32Array,
): void {
  if (!opts.showAxes || widthCss < 90 || heightCss < 90) return;
  const p0 = projectWorldWithMatrix(viewProj, 0, 0, 0, widthCss, heightCss);
  const step = 0.25;
  const px = projectWorldWithMatrix(viewProj, step, 0, 0, widthCss, heightCss);
  const py = projectWorldWithMatrix(viewProj, 0, step, 0, widthCss, heightCss);
  const pz = projectWorldWithMatrix(viewProj, 0, 0, step, widthCss, heightCss);

  const originX = 26;
  const originY = heightCss - 24;
  const maxLen = 19;
  const labels = opts.dimLabels ?? ["slice", "row", "col"];
  const rawAxes = [
    { dx: px.x - p0.x, dy: px.y - p0.y, depth: px.depth - p0.depth, color: "#ff5c7a", name: (labels[2] || "C")[0].toUpperCase() },
    { dx: py.x - p0.x, dy: py.y - p0.y, depth: py.depth - p0.depth, color: "#5ce67d", name: (labels[1] || "R")[0].toUpperCase() },
    { dx: pz.x - p0.x, dy: pz.y - p0.y, depth: pz.depth - p0.depth, color: "#4db8ff", name: (labels[0] || "Z")[0].toUpperCase() },
  ];
  const maxMag = Math.max(1e-4, ...rawAxes.map((a) => Math.hypot(a.dx, a.dy)));
  rawAxes.sort((a, b) => b.depth - a.depth);

  ctx.save();
  ctx.font = `bold 9px ${WIDGET_UI_FONT}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const ax of rawAxes) {
    const mag = Math.hypot(ax.dx, ax.dy);
    const scale = maxLen / maxMag;
    const sx = ax.dx * scale;
    const sy = ax.dy * scale;
    const tipX = originX + sx;
    const tipY = originY + sy;
    const ux = mag > 1e-4 ? ax.dx / mag : 0;
    const uy = mag > 1e-4 ? ax.dy / mag : 0;
    const near = ax.depth <= 0;

    ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(originX, originY);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();

    ctx.strokeStyle = ax.color;
    ctx.globalAlpha = near ? 1.0 : 0.72;
    ctx.lineWidth = near ? 1.8 : 1.4;
    ctx.beginPath();
    ctx.moveTo(originX, originY);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();

    if (near && mag > 2) {
      ctx.beginPath();
      ctx.arc(tipX, tipY, 2.0, 0, Math.PI * 2);
      ctx.fillStyle = ax.color;
      ctx.fill();
    }

    const labelDist = Math.max(10, mag * scale + 7);
    const lx = originX + ux * labelDist;
    const ly = originY + uy * labelDist;
    ctx.globalAlpha = 1.0;
    ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
    ctx.fillText(ax.name, lx + 0.7, ly + 0.7);
    ctx.fillStyle = ax.color;
    ctx.fillText(ax.name, lx, ly);
  }
  ctx.restore();
}

function drawScaleBarAndStretchBadge(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
  viewMatrix: Float32Array,
  viewProj: Float32Array,
): void {
  const stretch = opts.sliceStretch ?? 1;
  if (Math.abs(stretch - 1) > 0.05 && widthCss >= 120 && heightCss >= 90) {
    const label = `Z×${Number(stretch.toFixed(1))}`;
    ctx.save();
    ctx.font = `bold 9px ${WIDGET_UI_FONT}`;
    const tw = ctx.measureText(label).width;
    const pw = tw + 8;
    const ph = 14;
    const bx = widthCss - pw - 8;
    const by = 8;
    ctx.fillStyle = opts.darkTheme ? "rgba(11, 13, 18, 0.68)" : "rgba(255, 255, 255, 0.78)";
    drawRoundedRectPath(ctx, bx, by, pw, ph, 3);
    ctx.fill();
    ctx.strokeStyle = opts.darkTheme ? "rgba(255, 255, 255, 0.22)" : "rgba(0, 0, 0, 0.22)";
    ctx.lineWidth = 0.8;
    drawRoundedRectPath(ctx, bx + 0.5, by + 0.5, pw - 1, ph - 1, 3);
    ctx.stroke();
    ctx.fillStyle = opts.darkTheme ? "#c8d0dc" : "#222";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, bx + pw * 0.5, by + ph * 0.5 + 0.5);
    ctx.restore();
  }

  if (opts.showScaleBar === false || !opts.orthographic || widthCss < 130 || heightCss < 90) return;
  const vz = Number(opts.voxelSizeA?.[0]) || 0;
  const vr = Number(opts.voxelSizeA?.[1]) || 0;
  const vc = Number(opts.voxelSizeA?.[2]) || 0;
  if (!(vr > 0 && vc > 0)) return;

  // Screen-right unit vector in world coords = row 0 of viewMatrix ([viewMatrix[0], viewMatrix[4], viewMatrix[8]])
  const sideX = viewMatrix[0];
  const sideY = viewMatrix[4];
  const sideZ = viewMatrix[8];
  const p0 = projectWorldWithMatrix(viewProj, 0, 0, 0, widthCss, heightCss);
  const p1 = projectWorldWithMatrix(viewProj, sideX * 0.25, sideY * 0.25, sideZ * 0.25, widthCss, heightCss);
  const pxPerWorld = Math.hypot(p1.x - p0.x, p1.y - p0.y) / 0.25;
  if (!Number.isFinite(pxPerWorld) || pxPerWorld <= 1e-3) return;

  const [nS, nR, nC] = opts.volumeShape;
  const [aX, aY, aZ] = opts.aspectRatio;
  const physZ = nS * (vz > 0 ? vz : 0.5 * (vr + vc));
  const physStepA = Math.hypot(
    sideX * ((nC * vc) / Math.max(1e-4, aX)),
    sideY * ((nR * vr) / Math.max(1e-4, aY)),
    sideZ * (physZ / Math.max(1e-4, aZ)),
  );
  if (!Number.isFinite(physStepA) || physStepA <= 1e-4) return;
  const pxPerA = pxPerWorld / physStepA;

  const targetPx = Math.min(82, Math.max(34, widthCss * 0.22));
  const niceA = roundToNiceValue(targetPx / pxPerA);
  if (!(niceA > 0)) return;
  const barPx = niceA * pxPerA;
  const text = formatScaleLabel(niceA, "A");

  const startX = opts.showAxes ? 60 : 12;
  const reservedRight = opts.showColorbar ? 102 : 12;
  if (startX + barPx > widthCss - reservedRight) return;
  const barY = heightCss - 15;

  ctx.save();
  ctx.font = `bold 11px ${WIDGET_UI_FONT}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";

  // Dark backdrop pill for high legibility over crystal lattice edges
  ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
  ctx.fillRect(startX - 1.5, barY - 1.5, barPx + 3, 5);
  ctx.fillStyle = opts.darkTheme ? "#f3f5f8" : "#111";
  ctx.fillRect(startX, barY, barPx, 2.2);

  const labelX = startX + barPx * 0.5;
  const labelY = barY - 3;
  ctx.fillStyle = opts.darkTheme ? "rgba(0, 0, 0, 0.78)" : "rgba(255, 255, 255, 0.85)";
  ctx.fillText(text, labelX + 0.8, labelY + 0.8);
  ctx.fillStyle = opts.darkTheme ? "#f3f5f8" : "#111";
  ctx.fillText(text, labelX, labelY);
  ctx.restore();
}

function drawCanvasColorbar(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
): void {
  if (!opts.showColorbar || widthCss < 120 || heightCss < 90) return;
  const lut = getDiffColormapLut(opts.cmapName || "plasma");
  const barW = Math.min(84, Math.max(48, Math.round(widthCss * 0.24)));
  const barH = 7;
  const padRight = 10;
  const padBottom = 18;
  const x0 = widthCss - padRight - barW;
  const y0 = heightCss - padBottom - barH;

  ctx.save();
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
  ctx.font = `9px ${WIDGET_UI_FONT}`;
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

function drawOverlayLayer(
  ctx: CanvasRenderingContext2D,
  widthCss: number,
  heightCss: number,
  opts: OverlayDrawOptions,
): ProjectedMarker[] {
  const { viewMatrix, viewProj } = computeVolumeViewProj(opts.camera, widthCss / heightCss, opts.orthographic);

  drawClipWireframe(ctx, widthCss, heightCss, opts, viewProj);
  drawOrientationTriad(ctx, widthCss, heightCss, opts, viewProj);
  drawScaleBarAndStretchBadge(ctx, widthCss, heightCss, opts, viewMatrix, viewProj);
  drawCanvasColorbar(ctx, widthCss, heightCss, opts);

  if (opts.crosshairVoxel) {
    const ch = projectVoxelWithMatrix(
      viewProj,
      opts.crosshairVoxel[0],
      opts.crosshairVoxel[1],
      opts.crosshairVoxel[2],
      opts.volumeShape,
      opts.aspectRatio,
      widthCss,
      heightCss,
    );
    if (ch.visible) {
      ctx.save();
      ctx.strokeStyle = "rgba(0, 0, 0, 0.7)";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(ch.x - 7, ch.y);
      ctx.lineTo(ch.x + 7, ch.y);
      ctx.moveTo(ch.x, ch.y - 7);
      ctx.lineTo(ch.x, ch.y + 7);
      ctx.stroke();

      ctx.strokeStyle = "#00e5ff";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(ch.x - 7, ch.y);
      ctx.lineTo(ch.x + 7, ch.y);
      ctx.moveTo(ch.x, ch.y - 7);
      ctx.lineTo(ch.x, ch.y + 7);
      ctx.stroke();
      ctx.restore();
    }
  }

  if (!opts.showMarkers || opts.markers.length === 0) return [];
  const projected = projectMarkersWithMatrix(
    viewProj,
    opts.markers,
    opts.panelIndex,
    opts.volumeShape,
    opts.aspectRatio,
    widthCss,
    heightCss,
    opts.clipMin,
    opts.clipMax,
    opts.markerSize,
  );

  const selectedSet = opts.selectedMarkerIndices ?? [];
  ctx.save();
  ctx.font = `10px ${WIDGET_UI_FONT}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const pm of projected) {
    const hovered = opts.hoveredMarkerIndex === pm.markerIndex;
    const pinSlot = selectedSet.indexOf(pm.markerIndex);
    const pinned = pinSlot >= 0;
    const r = hovered || pinned ? pm.radius + 2.2 : pm.radius;
    const stroke = pinned ? "#00e5ff" : (pm.marker.color || "#ffd166");
    ctx.beginPath();
    ctx.arc(pm.x, pm.y, r, 0, Math.PI * 2);
    ctx.fillStyle = stroke;
    ctx.globalAlpha = hovered || pinned ? 0.55 : 0.32;
    ctx.fill();
    ctx.globalAlpha = hovered || pinned ? 1.0 : 0.85;
    ctx.lineWidth = pinned ? 2.2 : (hovered ? 2.0 : 1.2);
    ctx.strokeStyle = hovered ? "#ffffff" : stroke;
    ctx.stroke();

    const tagText = pinned ? `#${pinSlot + 1}${pm.marker.label ? ` ${pm.marker.label}` : ""}` : pm.marker.label;
    if (tagText) {
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
      ctx.fillText(tagText, pm.x + r + 4, pm.y + 1);
      ctx.fillStyle = pinned ? "#00e5ff" : "#ffffff";
      ctx.fillText(tagText, pm.x + r + 3, pm.y);
    }
  }

  if (selectedSet.length === 2) {
    const mA = opts.markers[selectedSet[0]];
    const mB = opts.markers[selectedSet[1]];
    if (mA && mB) {
      const pA = projectVoxelWithMatrix(viewProj, mA.slice, mA.row, mA.col, opts.volumeShape, opts.aspectRatio, widthCss, heightCss);
      const pB = projectVoxelWithMatrix(viewProj, mB.slice, mB.row, mB.col, opts.volumeShape, opts.aspectRatio, widthCss, heightCss);
      if (pA.visible && pB.visible) {
        const vz = Number(opts.voxelSizeA?.[0]) || 0;
        const vr = Number(opts.voxelSizeA?.[1]) || 0;
        const vc = Number(opts.voxelSizeA?.[2]) || 0;
        const calibrated = vz > 0 && vr > 0 && vc > 0;
        const ds = mB.slice - mA.slice;
        const dr = mB.row - mA.row;
        const dc = mB.col - mA.col;
        const dist = calibrated
          ? Math.hypot(ds * vz, dr * vr, dc * vc)
          : Math.hypot(ds, dr, dc);
        const distLabel = calibrated ? `${formatNumber(dist, 2)} Å` : `${formatNumber(dist, 2)} vx`;

        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = "#00e5ff";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(pA.x, pA.y);
        ctx.lineTo(pB.x, pB.y);
        ctx.stroke();
        ctx.setLineDash([]);

        const mx = 0.5 * (pA.x + pB.x);
        const my = 0.5 * (pA.y + pB.y);
        ctx.font = `bold 10px ${WIDGET_UI_FONT}`;
        const tw = ctx.measureText(distLabel).width;
        ctx.fillStyle = "rgba(8, 12, 18, 0.85)";
        drawRoundedRectPath(ctx, mx - tw * 0.5 - 4, my - 8, tw + 8, 16, 3);
        ctx.fill();
        ctx.strokeStyle = "rgba(0, 229, 255, 0.7)";
        ctx.lineWidth = 0.9;
        drawRoundedRectPath(ctx, mx - tw * 0.5 - 4, my - 8, tw + 8, 16, 3);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#00e5ff";
        ctx.fillText(distLabel, mx, my + 0.5);
      }
    }
  }
  ctx.restore();
  return projected;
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
  return drawOverlayLayer(ctx, widthCss, heightCss, opts);
}

/** Paint a horizontal colormap bar onto a small canvas for Show3DVolume panel legends. */
export function paintColorbarCanvas(canvas: HTMLCanvasElement | null, cmapName: string): void {
  if (!canvas) return;
  const lut = getDiffColormapLut(cmapName);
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
 * crisp HiDPI-scaled projected overlays/markers, and optional borderless panel titles.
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
  const overlayScale = Math.max(1, Math.min(2.5, cellW / 400));
  const virtualW = cellW / overlayScale;
  const virtualH = cellH / overlayScale;
  const hasAnyTitle = panels.some((p) => p.title.length > 0);
  const titleH = hasAnyTitle ? Math.round(24 * overlayScale) : 0;
  const gap = 0;
  const totalW = cols * cellW;
  const totalH = rows * (cellH + titleH);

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

    if (scratchOverlay.width !== cellW) scratchOverlay.width = cellW;
    if (scratchOverlay.height !== cellH) scratchOverlay.height = cellH;
    const oCtx = scratchOverlay.getContext("2d");
    if (oCtx) {
      oCtx.setTransform(overlayScale, 0, 0, overlayScale, 0, 0);
      oCtx.clearRect(0, 0, virtualW, virtualH);
      drawOverlayLayer(oCtx, virtualW, virtualH, panel.overlayOpts);
      ctx.drawImage(scratchOverlay, ox, oy + titleH, cellW, cellH);
    }

    if (panel.title) {
      ctx.fillStyle = textCss;
      ctx.font = `bold ${Math.round(13 * overlayScale)}px ${WIDGET_UI_FONT}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(panel.title, ox + Math.round(6 * overlayScale), oy + titleH / 2);
    }
  });

  return out;
}
