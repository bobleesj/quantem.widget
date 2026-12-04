import * as React from "react";
import Box from "@mui/material/Box";
import { SPACING } from "../controlStyles";
import { roundToNiceValue } from "../figure";
import { formatNumber } from "../format";
import { WIDGET_UI_FONT } from "../theme";

export type ProfileLayout = {
  padLeft: number;
  plotW: number;
  padTop: number;
  plotH: number;
  valueMin: number;
  valueMax: number;
  totalDist: number;
  xUnit: string;
};

export type ProfileSeries = {
  values: Float32Array;
  color: string;
  active?: boolean;
  label?: string;
  transform?: (v: number) => number;
};

/**
 * Paint one or more line-profile curves with calibrated distance ticks, Y min/max,
 * and optional multi-series legend on a HiDPI canvas.
 */
export function drawMultiProfileSparkline(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  cssW: number,
  cssH: number,
  series: ProfileSeries[],
  distance: { total: number; unit: string } | null,
  emptyHint: string,
  isDark: boolean,
  options: { fontFamily?: string; yAlign?: "left" | "right" } = {},
): { base: ImageData; layout: ProfileLayout } | null {
  const fontFamily = options.fontFamily ?? WIDGET_UI_FONT;
  const yAlign = options.yAlign ?? "right";
  const dpr = window.devicePixelRatio || 1;
  canvas.width = cssW * dpr;
  canvas.height = cssH * dpr;
  ctx.scale(dpr, dpr);

  ctx.fillStyle = isDark ? "#1a1a1a" : "#f0f0f0";
  ctx.fillRect(0, 0, cssW, cssH);

  const valid = series.filter((s) => s.values.length >= 2);
  if (valid.length === 0) {
    ctx.font = `10px ${fontFamily}`;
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

  let valueMin = Infinity;
  let valueMax = -Infinity;
  for (const s of valid) {
    const xform = s.transform;
    for (let i = 0; i < s.values.length; i++) {
      const val = xform ? xform(s.values[i]) : s.values[i];
      if (val < valueMin) valueMin = val;
      if (val > valueMax) valueMax = val;
    }
  }
  const range = valueMax - valueMin || 1;
  const totalDist = distance ? distance.total : valid[0].values.length - 1;
  const xUnit = distance ? distance.unit : "px";

  for (const s of valid) {
    const xform = s.transform;
    const isActive = s.active ?? valid.length === 1;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = isActive ? 1.5 : 1;
    ctx.globalAlpha = isActive ? 1 : 0.5;
    ctx.beginPath();
    for (let i = 0; i < s.values.length; i++) {
      const val = xform ? xform(s.values[i]) : s.values[i];
      const x = padLeft + (i / (s.values.length - 1)) * plotW;
      const y = padTop + plotH - ((val - valueMin) / range) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  const tickY = padTop + plotH;
  ctx.strokeStyle = isDark ? "#555" : "#bbb";
  ctx.lineWidth = 0.5;
  const idealTicks = Math.max(2, Math.floor(plotW / 70));
  const tickStep = roundToNiceValue(totalDist / idealTicks);
  ctx.font = `9px ${fontFamily}`;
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
    ctx.beginPath();
    ctx.moveTo(x, tickY);
    ctx.lineTo(x, tickY + 3);
    ctx.stroke();
    ctx.textAlign = frac < 0.05 ? "left" : frac > 0.95 ? "right" : "center";
    const label = tick % 1 === 0 ? tick.toFixed(0) : tick.toFixed(1);
    ctx.fillText(i === ticks.length - 1 ? `${label} ${xUnit}` : label, x, tickY + 4);
  }

  ctx.font = `9px ${fontFamily}`;
  ctx.fillStyle = isDark ? "#888" : "#666";
  ctx.textAlign = yAlign;
  const yLabelX = yAlign === "left" ? 2 : padLeft - 3;
  ctx.textBaseline = "top";
  ctx.fillText(formatNumber(valueMax), yLabelX, padTop);
  ctx.textBaseline = "bottom";
  ctx.fillText(formatNumber(valueMin), yLabelX, padTop + plotH);

  ctx.strokeStyle = isDark ? "#555" : "#bbb";
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  ctx.moveTo(padLeft, padTop);
  ctx.lineTo(padLeft, padTop + plotH);
  ctx.lineTo(padLeft + plotW, padTop + plotH);
  ctx.stroke();

  if (valid.length > 1 && valid.some((s) => s.label)) {
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.font = `9px ${fontFamily}`;
    let legendX = cssW - 4;
    for (let k = valid.length - 1; k >= 0; k--) {
      const s = valid[k];
      if (!s.label) continue;
      const textW = ctx.measureText(s.label).width;
      ctx.globalAlpha = s.active ? 1 : 0.5;
      ctx.fillStyle = s.color;
      ctx.fillRect(legendX - textW - 10, 2, 6, 6);
      ctx.fillStyle = isDark ? "#aaa" : "#555";
      ctx.fillText(s.label, legendX, 1);
      legendX -= textW + 16;
    }
    ctx.globalAlpha = 1;
  }

  return {
    base: ctx.getImageData(0, 0, canvas.width, canvas.height),
    layout: { padLeft, plotW, padTop, plotH, valueMin, valueMax, totalDist, xUnit },
  };
}

/** Single-series convenience wrapper around `drawMultiProfileSparkline`. */
export function drawProfileSparkline(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  cssW: number,
  cssH: number,
  data: Float32Array | null,
  distance: { total: number; unit: string } | null,
  emptyHint: string,
  isDark: boolean,
  accent: string,
  options?: { fontFamily?: string; yAlign?: "left" | "right" },
): { base: ImageData; layout: ProfileLayout } | null {
  return drawMultiProfileSparkline(
    canvas,
    ctx,
    cssW,
    cssH,
    data ? [{ values: data, color: accent, active: true }] : [],
    distance,
    emptyHint,
    isDark,
    options,
  );
}

/** Redraw the saved base image, then hover crosshair, dots, and value readout at `cssX`. */
export function drawMultiProfileHover(
  ctx: CanvasRenderingContext2D,
  base: ImageData,
  layout: ProfileLayout,
  series: ProfileSeries[],
  cssX: number,
  isDark: boolean,
  fontFamily = WIDGET_UI_FONT,
): void {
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

  const valid = series.filter((s) => s.values.length >= 2);
  let displayVal: number | null = null;
  for (const s of valid) {
    const idx = Math.min(s.values.length - 1, Math.max(0, Math.round(frac * (s.values.length - 1))));
    const val = s.transform ? s.transform(s.values[idx]) : s.values[idx];
    const y = padTop + plotH - ((val - valueMin) / range) * plotH;
    const isActive = s.active ?? valid.length === 1;
    ctx.fillStyle = s.color;
    ctx.globalAlpha = isActive ? 1 : 0.5;
    ctx.beginPath();
    ctx.arc(cssX, y, 3, 0, Math.PI * 2);
    ctx.fill();
    if (isActive) displayVal = val;
  }
  ctx.globalAlpha = 1;

  if (displayVal !== null) {
    const label = `${formatNumber(displayVal)}  @  ${(frac * totalDist).toFixed(1)} ${xUnit}`;
    ctx.font = `bold 9px ${fontFamily}`;
    const textWidth = ctx.measureText(label).width;
    const labelX = Math.min(cssX + 6, padLeft + plotW - textWidth - 2);
    const labelY = padTop + 2;
    ctx.fillStyle = isDark ? "rgba(0,0,0,0.7)" : "rgba(255,255,255,0.8)";
    ctx.fillRect(labelX - 2, labelY - 1, textWidth + 4, 11);
    ctx.fillStyle = isDark ? "#fff" : "#000";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(label, labelX, labelY);
  }
  ctx.restore();
}

export function drawProfileHover(
  ctx: CanvasRenderingContext2D,
  base: ImageData,
  layout: ProfileLayout,
  data: Float32Array,
  cssX: number,
  isDark: boolean,
  accent: string,
  fontFamily = WIDGET_UI_FONT,
): void {
  drawMultiProfileHover(ctx, base, layout, [{ values: data, color: accent, active: true }], cssX, isDark, fontFamily);
}

/** Restore a profile sparkline's base image so the hover readout disappears when the pointer leaves. */
export function restoreProfileBase(canvas: HTMLCanvasElement | null, base: ImageData | null): void {
  if (!canvas || !base) return;
  canvas.getContext("2d")?.putImageData(base, 0, 0);
}

export interface ProfileSparklineProps {
  canvasRef: React.RefObject<HTMLCanvasElement | null>;
  maxWidth: number;
  height: number;
  onHeightChange: (height: number) => void;
  borderColor: string;
  accentColor: string;
  controlBg: string;
  ariaLabel?: string;
  resizable?: boolean;
  onMouseMove?: React.MouseEventHandler<HTMLCanvasElement>;
  onMouseLeave?: React.MouseEventHandler<HTMLCanvasElement>;
  containerSx?: Record<string, unknown>;
}

/** Shared resizable line-profile sparkline canvas + drag bar used across 2D and 4D-STEM viewers. */
export function ProfileSparkline({
  canvasRef,
  maxWidth,
  height,
  onHeightChange,
  borderColor,
  accentColor,
  controlBg,
  ariaLabel,
  resizable = true,
  onMouseMove,
  onMouseLeave,
  containerSx,
}: ProfileSparklineProps) {
  const cleanupRef = React.useRef<(() => void) | null>(null);
  const onChangeRef = React.useRef(onHeightChange);
  onChangeRef.current = onHeightChange;
  React.useEffect(() => () => { cleanupRef.current?.(); cleanupRef.current = null; }, []);

  const startResize = React.useCallback((event: React.MouseEvent | React.PointerEvent) => {
    event.preventDefault();
    cleanupRef.current?.();
    const startY = event.clientY;
    const startH = height;
    const onMove = (e: MouseEvent) => onChangeRef.current(Math.max(40, Math.min(300, startH + (e.clientY - startY))));
    const cleanup = () => {
      for (const ev of ["pointermove", "mousemove"] as const) document.removeEventListener(ev, onMove);
      for (const ev of ["pointerup", "pointercancel", "mouseup"] as const) document.removeEventListener(ev, cleanup);
      if (cleanupRef.current === cleanup) cleanupRef.current = null;
    };
    cleanupRef.current = cleanup;
    for (const ev of ["pointermove", "mousemove"] as const) document.addEventListener(ev, onMove);
    for (const ev of ["pointerup", "pointercancel", "mouseup"] as const) document.addEventListener(ev, cleanup);
  }, [height]);

  return (
    <Box sx={{ mt: `${SPACING.XS}px`, width: "100%", maxWidth, boxSizing: "border-box", ...containerSx }}>
      <canvas
        ref={canvasRef}
        aria-label={ariaLabel}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
        style={{
          width: "100%", height, display: "block", cursor: "crosshair",
          border: `1px solid ${borderColor}`, borderBottom: resizable ? "none" : `1px solid ${borderColor}`,
        }}
      />
      {resizable && (
        <Box
          onPointerDown={startResize}
          sx={{
            width: "100%", height: 4, cursor: "ns-resize", position: "relative", touchAction: "none",
            "@media (pointer: coarse)": { "&::before": { content: '""', position: "absolute", left: 0, right: 0, top: -20, bottom: -20 } },
            border: `1px solid ${borderColor}`, bgcolor: controlBg, "&:hover": { bgcolor: accentColor },
          }}
        />
      )}
    </Box>
  );
}
