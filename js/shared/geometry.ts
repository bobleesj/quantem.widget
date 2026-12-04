/** Distance from (col, row) to the segment (col0, row0)-(col1, row1); used for
 *  line-profile and ROI hit testing in image pixel units. */
export function pointToSegmentDistance(col: number, row: number, col0: number, row0: number, col1: number, row1: number): number {
  const deltaCol = col1 - col0;
  const deltaRow = row1 - row0;
  const lengthSquared = deltaCol * deltaCol + deltaRow * deltaRow;
  if (lengthSquared <= 1e-12) return Math.sqrt((col - col0) ** 2 + (row - row0) ** 2);
  // Fraction along the segment of the point's projection, clamped to the segment.
  const fraction = Math.max(0, Math.min(1, ((col - col0) * deltaCol + (row - row0) * deltaRow) / lengthSquared));
  return Math.sqrt((col - (col0 + fraction * deltaCol)) ** 2 + (row - (row0 + fraction * deltaRow)) ** 2);
}

type TouchPoint = { clientX: number; clientY: number };

export const touchDistance = (a: TouchPoint, b: TouchPoint) => Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
export const touchMidpoint = (a: TouchPoint, b: TouchPoint) => ({ x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2 });

/** Start of a one-finger pan: where it began and the view it began from. */
export function panGestureStart<S>(touch: TouchPoint, startState: S) {
  return {
    mode: "pan" as const,
    startX: touch.clientX,
    startY: touch.clientY,
    startDistance: 0,
    startMidX: touch.clientX,
    startMidY: touch.clientY,
    startState,
  };
}

/** Start of a two-finger pinch: its midpoint, finger distance (at least 1 px) and the view it began from. */
export function pinchGestureStart<S>(first: TouchPoint, second: TouchPoint, startState: S) {
  const mid = touchMidpoint(first, second);
  return {
    mode: "pinch" as const,
    startX: mid.x,
    startY: mid.y,
    startDistance: Math.max(1, touchDistance(first, second)),
    startMidX: mid.x,
    startMidY: mid.y,
    startState,
  };
}

export type TouchZoomGesture<S> = ReturnType<typeof panGestureStart<S>> | ReturnType<typeof pinchGestureStart<S>>;

export type ZoomPanView = { zoom: number; panX: number; panY: number };

/** Compute the updated zoom/pan view for a 1-finger pan or 2-finger pinch over a canvas (top-left origin). */
export function stepCanvasTouchZoomPan(
  start: TouchZoomGesture<ZoomPanView>,
  touches: ArrayLike<TouchPoint>,
  canvas: HTMLCanvasElement,
  minZoom: number,
  maxZoom: number,
): ZoomPanView | null {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / Math.max(1, rect.width);
  const scaleY = canvas.height / Math.max(1, rect.height);
  const base = start.startState;
  if (start.mode === "pinch" && touches.length >= 2) {
    const mid = touchMidpoint(touches[0], touches[1]);
    const startX = (start.startMidX - rect.left) * scaleX;
    const startY = (start.startMidY - rect.top) * scaleY;
    const currX = (mid.x - rect.left) * scaleX;
    const currY = (mid.y - rect.top) * scaleY;
    const imageX = (startX - base.panX) / base.zoom;
    const imageY = (startY - base.panY) / base.zoom;
    const zoom = Math.max(minZoom, Math.min(maxZoom, base.zoom * (touchDistance(touches[0], touches[1]) / start.startDistance)));
    return { zoom, panX: currX - imageX * zoom, panY: currY - imageY * zoom };
  }
  if (start.mode === "pan" && touches.length === 1) {
    return {
      zoom: base.zoom,
      panX: base.panX + (touches[0].clientX - start.startX) * scaleX,
      panY: base.panY + (touches[0].clientY - start.startY) * scaleY,
    };
  }
  return null;
}
