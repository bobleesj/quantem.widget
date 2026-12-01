import type { DisplayColormapEngine } from "../display/cpuColormap";
import type { ScaleBarOptions } from "../figure";
import { displayColormap } from "../show3d/flipSign";
import { exportTitleSlug } from "../shared/exportFormat";
import {
  annotationAnchorTransform,
  styleNumber,
  styleString,
  type PanelAnnotationSpec,
} from "../shared/panelOverlays";
import type { AnnotationDragState, PanelTitleStyle, ScaleBarStyle } from "./constants";
import { SYSTEM_FONT } from "./insetPlots";

/**
 * One colormapped bitmap per panel, each in its own colormap and at its
 * offscreen's size, through the engine's scaled pass. That pass reads packed
 * uint8 slots with the uint8 shader and resamples to the offscreen (packed
 * folder frames are drawn at canvas size), so it serves uint8 folder previews
 * and galleries with mixed panel colormaps; the settled paint and the live
 * contrast preview both use it, so a histogram drag shows what its release paints.
 */
export function renderScaledPanelBitmaps(
  engine: DisplayColormapEngine,
  panels: number[],
  ranges: { vmin: number; vmax: number }[],
  logScale: boolean,
  cmapNames: string[],
  offscreens: (HTMLCanvasElement | null | undefined)[],
  flipSign = false,
  isRgbFlags?: boolean[] | null,
): Promise<(ImageBitmap | null)[]> {
  return Promise.all(
    panels.map((panel, k) => {
      const offscreen = offscreens[panel];
      const name = cmapNames[panel];
      const flipPanel = Boolean(flipSign) && !isRgbFlags?.[panel];
      const { name: lutName, lut } = displayColormap(name, flipPanel);
      return offscreen
        ? engine.renderSlotScaledToImageBitmapAsync(
            panel,
            ranges[k] || { vmin: 0, vmax: 1 },
            logScale,
            offscreen.width,
            offscreen.height,
            lutName,
            lut,
          )
        : Promise.resolve(null);
    }),
  );
}

export function panelTitleChromeSx(
  style: PanelTitleStyle | undefined,
  defaults: Record<string, unknown> = {},
): Record<string, unknown> {
  const titleStyle = style || {};
  const borderWidth = Math.max(0, styleNumber(titleStyle.border_width, 0));
  const background = styleString(titleStyle.bg);
  const align = styleString(titleStyle.align, String(defaults.textAlign || "center"));
  const maxWidth = titleStyle.max_width;
  const mode = typeof maxWidth === "string" ? maxWidth : "";
  const sx: Record<string, unknown> = {
    ...defaults,
    color: styleString(titleStyle.fg, String(defaults.color || "rgba(255,255,255,0.95)")),
    bgcolor: background || defaults.bgcolor,
    border:
      borderWidth > 0
        ? `${borderWidth}px solid ${styleString(titleStyle.border_color, "rgba(255,255,255,0.35)")}`
        : defaults.border,
    borderRadius:
      titleStyle.radius != null ? `${Math.max(0, styleNumber(titleStyle.radius, 0))}px` : defaults.borderRadius,
    px: titleStyle.pad_x != null ? `${Math.max(0, styleNumber(titleStyle.pad_x, 0))}px` : defaults.px,
    py: titleStyle.pad_y != null ? `${Math.max(0, styleNumber(titleStyle.pad_y, 0))}px` : defaults.py,
    fontWeight: titleStyle.font_weight != null ? titleStyle.font_weight : defaults.fontWeight,
    fontFamily: styleString(titleStyle.font_family, String(defaults.fontFamily || SYSTEM_FONT)),
    opacity:
      titleStyle.opacity != null ? Math.max(0, Math.min(1, styleNumber(titleStyle.opacity, 1))) : defaults.opacity,
    textAlign: align,
    WebkitTextStroke:
      styleNumber(titleStyle.outline_width, 0) > 0
        ? `${styleNumber(titleStyle.outline_width, 0)}px ${styleString(titleStyle.outline_color, "rgba(0,0,0,0.85)")}`
        : undefined,
    paintOrder: styleNumber(titleStyle.outline_width, 0) > 0 ? "stroke fill" : undefined,
    maxWidth: mode && mode !== "panel" && mode !== "hug" ? mode : defaults.maxWidth,
    width: mode === "panel" ? defaults.width || "calc(100% - 56px)" : defaults.width,
    boxSizing: "border-box",
  };
  if (mode === "hug") {
    sx.left =
      defaults.left != null && defaults.width != null
        ? `calc(${String(defaults.left)} + (${String(defaults.width)}) / 2)`
        : "50%";
    sx.right = "auto";
    sx.width = "fit-content";
    sx.maxWidth = "calc(100% - 16px)";
    sx.transform = defaults.transform
      ? `${String(defaults.transform)} translateX(-50%)`
      : "translateX(-50%)";
  }
  if (Number.isFinite(Number(titleStyle.x)) || Number.isFinite(Number(titleStyle.y))) {
    const offset = Array.isArray(titleStyle.offset) ? titleStyle.offset.map(Number) : [0, 0];
    const left = Number.isFinite(Number(titleStyle.x)) ? Number(titleStyle.x) * 100 : 50;
    const top = Number.isFinite(Number(titleStyle.y)) ? Number(titleStyle.y) * 100 : 0;
    sx.left = `calc(${left}% + ${Number(offset[0] || 0)}px)`;
    sx.top = `calc(${top}% + ${Number(offset[1] || 0)}px)`;
    sx.right = "auto";
    sx.bottom = "auto";
    sx.width = mode === "panel" ? sx.width : "fit-content";
    sx.maxWidth = sx.maxWidth || "calc(100% - 16px)";
    sx.transform = annotationAnchorTransform(styleString(titleStyle.anchor, "top-center"));
  }
  return sx;
}

export function annotationAnchorFractions(anchor: string | undefined): [number, number] {
  const value = anchor || "top-left";
  const x = value.endsWith("right") ? 1 : value.endsWith("center") || value === "center" ? 0.5 : 0;
  const y = value.startsWith("bottom") ? 1 : value.startsWith("center") || value === "center" ? 0.5 : 0;
  return [x, y];
}

export function draggableAnnotationSpec(
  spec: PanelAnnotationSpec,
  element: HTMLElement,
  container: HTMLElement,
): PanelAnnotationSpec {
  if (Array.isArray(spec.box) && spec.box.length === 4) return { ...spec };
  if (Number.isFinite(spec.x) && Number.isFinite(spec.y)) return { ...spec };
  const containerRect = container.getBoundingClientRect();
  const elementRect = element.getBoundingClientRect();
  const anchor = spec.anchor || spec.position || "top-left";
  const [anchorFracX, anchorFracY] = annotationAnchorFractions(anchor);
  const panelWidth = Math.max(1, containerRect.width);
  const panelHeight = Math.max(1, containerRect.height);
  return {
    ...spec,
    anchor,
    x: Math.max(0, Math.min(1, (elementRect.left - containerRect.left + elementRect.width * anchorFracX) / panelWidth)),
    y: Math.max(0, Math.min(1, (elementRect.top - containerRect.top + elementRect.height * anchorFracY) / panelHeight)),
  };
}

export function updateAnnotationFromDrag(
  drag: AnnotationDragState,
  clientX: number,
  clientY: number,
): PanelAnnotationSpec {
  const dx = (clientX - drag.startClientX) / Math.max(1, drag.panelWidth);
  const dy = (clientY - drag.startClientY) / Math.max(1, drag.panelHeight);
  const next = { ...drag.original };
  if (Array.isArray(next.box) && next.box.length === 4) {
    const [left, top, boxW, boxH] = next.box;
    next.box = [
      Math.max(0, Math.min(1 - Math.max(0, boxW), left + dx)),
      Math.max(0, Math.min(1 - Math.max(0, boxH), top + dy)),
      boxW,
      boxH,
    ];
    return next;
  }
  next.x = Math.max(0, Math.min(1, styleNumber(next.x, 0) + dx));
  next.y = Math.max(0, Math.min(1, styleNumber(next.y, 0) + dy));
  return next;
}

/**
 * The entries of a synced index list that fall in [0, count), as a Set. Hidden
 * panel lists round and hidden page-slot lists truncate, matching how each list
 * is written, so `snap` picks which; out-of-range or non-finite entries are
 * dropped rather than hiding a panel that does not exist.
 */
export function validIndexSet(values: number[] | undefined, count: number, snap: (value: number) => number): Set<number> {
  const indices = new Set<number>();
  for (const value of values || []) {
    const index = snap(Number(value));
    if (Number.isFinite(index) && index >= 0 && index < count) indices.add(index);
  }
  return indices;
}

/** A rotation as 0 to 3 counter-clockwise quarter turns, the unit image_rotations holds. */
export function quarterTurns(rotation: number): number {
  return ((Math.round(rotation) % 4) + 4) % 4;
}

export function makeHtmlExportFilename(
  title: string,
  nImages: number,
  height: number,
  width: number,
  encoding: "full" | "uint8",
): string {
  const slug = exportTitleSlug(title, "show2d");
  const shape = nImages > 1 ? `${nImages}x${height}x${width}` : `${height}x${width}`;
  const suffix = encoding === "uint8" ? "quantized" : "exact";
  return `${slug}_${shape}_${suffix}.html`;
}

export function makeSvgExportFilename(
  title: string,
  nImages: number,
  height: number,
  width: number,
  scale: number,
): string {
  const slug = exportTitleSlug(title, "show2d");
  const shape = nImages > 1 ? `${nImages}x${height}x${width}` : `${height}x${width}`;
  return `${slug}_${shape}_svg_${scale}x.svg`;
}

export function scaledCanvasPngDataUrl(canvas: HTMLCanvasElement, scale: number, smooth: boolean): string {
  const exportScale = Math.max(1, Math.min(8, Number.isFinite(scale) ? scale : 2));
  const out = document.createElement("canvas");
  out.width = Math.max(1, Math.round(canvas.width * exportScale));
  out.height = Math.max(1, Math.round(canvas.height * exportScale));
  const ctx = out.getContext("2d");
  if (!ctx) return canvas.toDataURL("image/png");
  ctx.imageSmoothingEnabled = smooth;
  ctx.drawImage(canvas, 0, 0, out.width, out.height);
  return out.toDataURL("image/png");
}

/** Map the scale_bar_* traits onto the shared scale bar options. The label is
 *  lifted with a hard 1 px offset copy (not a blurred canvas shadow) so the SVG
 *  export, which has no canvas shadow, matches the on-screen bar. */
export function show2dScaleBarOptions(
  position: string,
  requestedPhysical: number | null | undefined,
  requestedLabel: string | null | undefined,
  style: ScaleBarStyle | null | undefined,
  showZoomIndicator: boolean,
): ScaleBarOptions {
  const shadowColor = styleString(style?.shadow_color, "rgba(0,0,0,0.85)");
  return {
    position: position === "bottom-left" ? "bottom-left" : "bottom-right",
    showZoomIndicator,
    physicalLength: requestedPhysical,
    label: requestedLabel,
    offset: scaleBarOffset(style),
    barThickness: Math.max(0.5, styleNumber(style?.bar_height, 5)),
    labelGap: styleNumber(style?.label_gap, 4),
    font: scaleBarCanvasFont(style),
    color: styleString(style?.color, "#fff"),
    textShadow: { kind: "offset", color: shadowColor },
    barShadowColor: style?.shadow_color == null ? null : shadowColor,
    outline: {
      color: styleString(style?.outline_color, "rgba(0,0,0,0.85)"),
      width: Math.max(0, styleNumber(style?.outline_width, 0)),
    },
    // The zoom label sits on the default bar's baseline even when bar_height changes.
    zoomIndicatorGap: 7,
  };
}

export function scaleBarOffset(style?: ScaleBarStyle | null): [number, number] {
  const raw = style?.offset;
  if (!Array.isArray(raw) || raw.length < 2) return [0, 0];
  const x = Number(raw[0]);
  const y = Number(raw[1]);
  return [Number.isFinite(x) ? x : 0, Number.isFinite(y) ? y : 0];
}

export function scaleBarFontFamily(style?: ScaleBarStyle | null): string {
  return styleString(style?.font_family, SYSTEM_FONT);
}

export function scaleBarFontSize(style?: ScaleBarStyle | null): number {
  return Math.max(1, styleNumber(style?.font_size, 16));
}

export function scaleBarCanvasFont(style?: ScaleBarStyle | null): string {
  const weight = style?.font_weight;
  const weightText =
    weight !== undefined && weight !== null && String(weight).trim() ? `${String(weight).trim()} ` : "";
  return `${weightText}${scaleBarFontSize(style)}px ${scaleBarFontFamily(style)}`;
}
