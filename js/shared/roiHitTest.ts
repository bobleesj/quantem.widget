/**
 * Shared ROI hit-testing and edge-resize geometry for Show2D and Show3D.
 */

export interface RoiGeometry {
  row: number;
  col: number;
  shape: string;
  radius: number;
  radius_inner: number;
  width: number;
  height: number;
}

export interface RoiResizeAnchor {
  pointerRow: number;
  pointerCol: number;
  radius: number;
  radiusInner: number;
  width: number;
  height: number;
  rows: boolean;
  cols: boolean;
}

/** Index of the topmost ROI containing `(imgCol, imgRow)`, or -1. */
export function hitTestRoiList(
  roiList: readonly RoiGeometry[] | null | undefined,
  imgCol: number,
  imgRow: number,
): number {
  if (!roiList) return -1;
  for (let i = roiList.length - 1; i >= 0; i--) {
    const roi = roiList[i];
    const shape = roi.shape || "circle";
    if (shape === "circle" || shape === "annular") {
      if (Math.hypot(imgCol - roi.col, imgRow - roi.row) <= roi.radius) return i;
    } else if (shape === "square") {
      if (Math.abs(imgCol - roi.col) <= roi.radius && Math.abs(imgRow - roi.row) <= roi.radius) return i;
    } else if (shape === "rectangle") {
      if (Math.abs(imgCol - roi.col) <= roi.width / 2 && Math.abs(imgRow - roi.row) <= roi.height / 2) return i;
    }
  }
  return -1;
}

/** Whether `(imgCol, imgRow)` lies within `hitArea` pixels of an ROI's outer border. */
export function isNearRoiEdge(imgCol: number, imgRow: number, roi: RoiGeometry, hitArea: number): boolean {
  const shape = roi.shape || "circle";
  if (shape === "circle" || shape === "annular") {
    return Math.abs(Math.hypot(imgCol - roi.col, imgRow - roi.row) - roi.radius) < hitArea;
  }
  if (shape === "square") {
    const dc = Math.abs(imgCol - roi.col);
    const dr = Math.abs(imgRow - roi.row);
    return (dc <= roi.radius + hitArea && dr <= roi.radius + hitArea)
      && (Math.abs(dc - roi.radius) < hitArea || Math.abs(dr - roi.radius) < hitArea);
  }
  if (shape === "rectangle") {
    const dc = Math.abs(imgCol - roi.col);
    const dr = Math.abs(imgRow - roi.row);
    const halfW = roi.width / 2;
    const halfH = roi.height / 2;
    return (dc <= halfW + hitArea && dr <= halfH + hitArea)
      && (Math.abs(dc - halfW) < hitArea || Math.abs(dr - halfH) < hitArea);
  }
  return false;
}

/** Whether `(imgCol, imgRow)` lies within `hitArea` pixels of an annular ROI's inner ring. */
export function isNearRoiInnerEdge(imgCol: number, imgRow: number, roi: RoiGeometry, hitArea: number): boolean {
  if (roi.shape !== "annular") return false;
  return Math.abs(Math.hypot(imgCol - roi.col, imgRow - roi.row) - roi.radius_inner) < hitArea;
}

/** Anchor state captured on pointerdown when starting an ROI edge resize. */
export function createRoiResizeAnchor(roi: RoiGeometry, imgCol: number, imgRow: number, hitArea: number): RoiResizeAnchor {
  const rectangle = roi.shape === "rectangle";
  return {
    pointerRow: imgRow,
    pointerCol: imgCol,
    radius: roi.radius,
    radiusInner: roi.radius_inner,
    width: roi.width,
    height: roi.height,
    rows: !rectangle || Math.abs(Math.abs(imgRow - roi.row) - roi.height / 2) < hitArea,
    cols: !rectangle || Math.abs(Math.abs(imgCol - roi.col) - roi.width / 2) < hitArea,
  };
}
