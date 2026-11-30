/**
 * Gallery grid sizing calculation for Show2D so explicit column counts (e.g. Columns=4 at 1440px)
 * do not spuriously wrap onto two rows when panels and gaps fit within the viewport/container.
 */

export type GalleryGridLayout = {
  galleryGridWidth: number;
  galleryGridColumns: string;
};

/** Root horizontal padding (MUI `p: 2` -> 16 px left + 16 px right) plus minor browser frame slack. */
const FIT_SUBPIXEL_TOLERANCE_PX = 40;

export function resolveGalleryGridLayout(params: {
  isGallery: boolean;
  effectiveNcols: number;
  canvasW: number;
  panelGapPx: number;
  galleryOuterBorderPx: number;
  containerWidth?: number | null;
}): GalleryGridLayout {
  const {
    isGallery,
    effectiveNcols,
    canvasW,
    panelGapPx,
    galleryOuterBorderPx,
    containerWidth,
  } = params;

  if (!isGallery) {
    return {
      galleryGridWidth: canvasW,
      galleryGridColumns: `repeat(auto-fit, minmax(min(100%, ${canvasW}px), ${canvasW}px))`,
    };
  }

  const cols = Math.max(1, effectiveNcols);
  const gap = Math.max(0, panelGapPx);
  const outer = Math.max(0, galleryOuterBorderPx);
  const galleryGridWidth = cols * canvasW + (cols - 1) * gap + 2 * outer;

  // Keep the requested column count on a single row whenever panels + gaps fit cleanly
  // (accounting for minor subpixel / container-padding deltas such as 1440px with `p: 2`),
  // while still allowing `auto-fit` wrapping if the host container is significantly narrower.
  const hasMeasuredWidth = typeof containerWidth === "number" && Number.isFinite(containerWidth) && containerWidth > 0;
  const innerRequired = cols * canvasW + (cols - 1) * gap;
  const availableInner = hasMeasuredWidth ? Math.max(0, containerWidth! - 2 * outer) : innerRequired;
  const perColShrinkIfForced = cols > 0 ? Math.max(0, innerRequired - availableInner) / cols : 0;
  const fitsRequestedCols = !hasMeasuredWidth
    || availableInner >= innerRequired
    || (innerRequired - availableInner <= FIT_SUBPIXEL_TOLERANCE_PX && perColShrinkIfForced <= canvasW * 0.1);

  const galleryGridColumns = fitsRequestedCols
    ? `repeat(${cols}, minmax(0, ${canvasW}px))`
    : `repeat(auto-fit, minmax(min(100%, ${canvasW}px), ${canvasW}px))`;

  return { galleryGridWidth, galleryGridColumns };
}
