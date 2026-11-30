export interface RowColumnMetricsInput {
  mainRowWidth: number;
  dpPreferredWidth: number;
  fftDocked: boolean;
  panelGap: number;
  defaultSize: number;
  minSize: number;
}

export interface RowColumnMetrics {
  sideBySideLimit: number;
  fittedDpWidth: number;
  sharedImageRoom: number;
}

export interface ViCanvasSizeInput {
  cap: number;
  sharedImageRoom: number;
  mainRowWidth: number;
  syncResize: boolean;
  liveStream: boolean;
  shapeRows: number;
  shapeCols: number;
  viewportHeight: number;
  defaultSize: number;
  minSize: number;
  dpDefaultSize: number;
}

export function computeRowColumnMetrics(input: RowColumnMetricsInput): RowColumnMetrics {
  const { mainRowWidth, dpPreferredWidth, fftDocked, panelGap, defaultSize, minSize } = input;
  if (mainRowWidth <= 0) {
    return {
      sideBySideLimit: Infinity,
      fittedDpWidth: dpPreferredWidth,
      sharedImageRoom: defaultSize,
    };
  }
  // Below 700 px the main flex container stacks panels vertically, so panels do not split the row.
  if (mainRowWidth <= 700) {
    const sideBySideLimit = Math.max(minSize, mainRowWidth);
    const fittedDpWidth = Math.min(dpPreferredWidth, sideBySideLimit);
    const sharedImageRoom = Math.max(minSize, Math.min(defaultSize, mainRowWidth));
    return { sideBySideLimit, fittedDpWidth, sharedImageRoom };
  }
  const panels = fftDocked ? 3 : 2;
  const sideBySideLimit = Math.max(minSize, Math.floor((mainRowWidth - panelGap * (panels - 1)) / panels));
  const fittedDpWidth = Math.min(dpPreferredWidth, sideBySideLimit);
  const roomPanels = fftDocked ? 2 : 1;
  const sharedImageRoom = Math.max(
    minSize,
    Math.floor((mainRowWidth - fittedDpWidth - panelGap * roomPanels) / roomPanels),
  );
  return { sideBySideLimit, fittedDpWidth, sharedImageRoom };
}

export function computeViCanvasSizePx(input: ViCanvasSizeInput): number {
  const {
    cap,
    sharedImageRoom,
    mainRowWidth,
    syncResize,
    liveStream,
    shapeRows,
    shapeCols,
    viewportHeight,
    defaultSize,
    minSize,
    dpDefaultSize,
  } = input;
  const room = (syncResize || liveStream) ? sharedImageRoom : Math.max(sharedImageRoom, mainRowWidth || defaultSize);
  if (cap > 0) {
    return Math.min(cap, room);
  }
  if (mainRowWidth > 0 && mainRowWidth <= 700) {
    return Math.max(minSize, Math.min(sharedImageRoom, defaultSize));
  }
  // Keep unconfigured desktop VI compact enough that VI controls, histogram, and resize grip
  // fit comfortably above the fold inside a standard 900 px viewport.
  const effectiveHeight = viewportHeight > 0 ? viewportHeight : 900;
  const maxAutoHeight = Math.max(dpDefaultSize, Math.min(defaultSize, effectiveHeight - 360));
  const autoCap = shapeRows > 0 && shapeCols > shapeRows
    ? Math.min(Math.round(maxAutoHeight * (shapeCols / shapeRows)), Math.round(defaultSize * 1.35))
    : maxAutoHeight;
  return Math.max(minSize, Math.min(sharedImageRoom, autoCap));
}
