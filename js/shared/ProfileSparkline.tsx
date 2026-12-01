import * as React from "react";
import Box from "@mui/material/Box";
import { SPACING } from "../controlStyles";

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
