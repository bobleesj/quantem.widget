import type { useModel } from "@anywidget/react";
import type { ViProductMaps } from "./constants";
import { streamedProductsOf } from "./streamedProducts";

type Show4DSTEMModel = ReturnType<typeof useModel>;

/**
 * Locate the precomputed product maps (DPC, iDPC, direct ptychography) Python sent for one VI
 * source: vi_product_maps_bytes holds float32 [label, frame, scan row, scan col].
 * Null when that source has no map, so the caller falls back to the ROI image.
 */
export function viProductStreamed(model: Show4DSTEMModel): string[] {
  const streamed = model.get("vi_product_streamed");
  return Array.isArray(streamed) ? (streamed as string[]) : [];
}

/** One scan's image of a label the kernel streams one scan at a time (`vi_product_streamed`), blank when that
 *  scan has none; null for a label that travels in the stack. */
export function viStreamedFrameView(model: Show4DSTEMModel, source: string, frame: number, scanRows: number, scanCols: number): DataView | null {
  if (!viProductStreamed(model).includes(source)) return null;
  const ids = model.get("_stream_source_ids");
  const id = Array.isArray(ids) ? String(ids[frame] ?? "") : "";
  const image = streamedProductsOf(model).image(source, id, scanRows, scanCols);
  return new DataView(image.buffer, image.byteOffset, image.byteLength);
}

export function viProductMaps(model: Show4DSTEMModel, source: string, scanRows: number, scanCols: number): ViProductMaps | null {
  const streamed = viProductStreamed(model);
  const labels = (Array.isArray(model.get("vi_product_labels")) ? (model.get("vi_product_labels") as string[]) : [])
    .filter((label) => !streamed.includes(label));
  const productIndex = labels.indexOf(source);
  if (productIndex < 0) return null;
  const bytes = model.get("vi_product_maps_bytes") as DataView | undefined;
  if (!bytes || bytes.byteLength === 0) return null;
  const frames = Math.max(1, Math.round(Number(model.get("vi_product_map_frames") || 1)));
  return { bytes, productIndex, frames, pixels: Math.max(1, scanRows * scanCols) };
}

/** Byte offset of one frame's map (frame clamped to the stored frames), or null when the payload is too short. */
export function viProductMapOffset(maps: ViProductMaps, frame: number): number | null {
  const clampedFrame = maps.frames <= 1 ? 0 : Math.max(0, Math.min(maps.frames - 1, frame));
  const start = (maps.productIndex * maps.frames + clampedFrame) * maps.pixels * 4;
  return start + maps.pixels * 4 > maps.bytes.byteLength ? null : start;
}

/** The current frame's product map for the active (or given) VI source, as a view into the shared payload. */
export function viProductFrameView(
  model: Show4DSTEMModel,
  scanRows: number,
  scanCols: number,
  sourceOverride?: string,
): DataView | null {
  // Python writes the canonical source names (roi, DPC_row, DPC_col, iDPC, direct ptychography) back to the model.
  const source = sourceOverride ?? model.get("vi_source");
  if (source === "roi") return null;
  const streamedView = viStreamedFrameView(model, source, Math.round(Number(model.get("frame_idx") || 0)), scanRows, scanCols);
  if (streamedView) return streamedView;
  const maps = viProductMaps(model, source, scanRows, scanCols);
  if (!maps) return null;
  const start = viProductMapOffset(maps, Math.round(Number(model.get("frame_idx") || 0)));
  if (start === null) return null;
  return new DataView(maps.bytes.buffer, maps.bytes.byteOffset + start, maps.pixels * 4);
}

/** The active source's product maps for several frames, stacked in panel order for the compare grid. */
export function viProductStackForIndices(
  model: Show4DSTEMModel,
  indices: number[],
  scanRows: number,
  scanCols: number,
): DataView | null {
  const source = model.get("vi_source");
  if (source === "roi" || indices.length === 0) return null;
  if (viProductStreamed(model).includes(source)) {
    const pixels = Math.max(1, scanRows * scanCols);
    const stack = new Float32Array(indices.length * pixels);
    for (let slot = 0; slot < indices.length; slot++) {
      const view = viStreamedFrameView(model, source, Math.round(Number(indices[slot]) || 0), scanRows, scanCols)!;
      stack.set(new Float32Array(view.buffer, view.byteOffset, pixels), slot * pixels);
    }
    return new DataView(stack.buffer);
  }
  const maps = viProductMaps(model, source, scanRows, scanCols);
  if (!maps) return null;
  const stack = new Float32Array(indices.length * maps.pixels);
  for (let slot = 0; slot < indices.length; slot++) {
    const start = viProductMapOffset(maps, Math.round(Number(indices[slot]) || 0));
    if (start === null) return null;
    stack.set(new Float32Array(maps.bytes.buffer, maps.bytes.byteOffset + start, maps.pixels), slot * maps.pixels);
  }
  return new DataView(stack.buffer);
}
