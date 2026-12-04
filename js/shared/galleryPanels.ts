/**
 * Shared gallery panel visibility, selection, ordering, and contrast-percent helpers
 * used by Show2D and Show3D.
 */
import { normalizeHiddenPageSlots } from "./panelOverlays";

export interface PanelHiddenContext {
  isPaged: boolean;
  activePageStart: number;
  activePageEnd: number;
  activePanelCount: number;
  totalPanelCount: number;
  hiddenPageSlots: readonly number[] | undefined;
  hiddenPanels: readonly number[] | undefined;
}

export type PanelHiddenUpdate =
  | { kind: "pageSlots"; slots: number[] }
  | { kind: "panels"; panels: number[] }
  | null;

function validIndices(values: readonly number[] | undefined, limit: number, norm: (n: number) => number): Set<number> {
  const out = new Set<number>();
  for (const value of values || []) {
    const idx = norm(Number(value));
    if (Number.isFinite(idx) && idx >= 0 && idx < limit) out.add(idx);
  }
  return out;
}

/** Compute the next hidden-panel state when hiding/showing a batch of panel indices. */
export function computePanelsHiddenUpdate(
  panels: readonly number[],
  hidden: boolean,
  ctx: PanelHiddenContext,
  norm: (n: number) => number = Math.round,
): PanelHiddenUpdate {
  const panelSet = validIndices(panels, ctx.totalPanelCount, norm);
  if (panelSet.size === 0) return null;
  if (ctx.isPaged) {
    const next = validIndices(ctx.hiddenPageSlots, ctx.activePanelCount, Math.trunc);
    for (const panel of panelSet) {
      if (panel < ctx.activePageStart || panel >= ctx.activePageEnd) continue;
      const slot = panel - ctx.activePageStart;
      if (hidden) next.add(slot);
      else next.delete(slot);
    }
    if (ctx.activePanelCount - next.size <= 0) return null;
    return { kind: "pageSlots", slots: normalizeHiddenPageSlots(Array.from(next), ctx.activePanelCount) };
  }
  const next = validIndices(ctx.hiddenPanels, ctx.totalPanelCount, norm);
  for (const panel of panelSet) {
    if (hidden) next.add(panel);
    else next.delete(panel);
  }
  if (next.size >= ctx.totalPanelCount) return null;
  return { kind: "panels", panels: Array.from(next).sort((a, b) => a - b) };
}

/** Compute the next selected panel list on click/Shift-click/Cmd-or-Ctrl-click. */
export function computePanelSelectionClick(
  panel: number,
  orderedVisible: readonly number[],
  selectedSet: ReadonlySet<number>,
  selectedVisible: readonly number[],
  lastSelected: number | null,
  fallbackAnchor: number,
  mods: { shiftKey: boolean; metaKey: boolean; ctrlKey: boolean },
): number[] {
  if (mods.shiftKey) {
    const anchor = lastSelected !== null && orderedVisible.includes(lastSelected)
      ? lastSelected
      : (selectedVisible[selectedVisible.length - 1] ?? fallbackAnchor);
    const anchorPos = orderedVisible.indexOf(anchor);
    const panelPos = orderedVisible.indexOf(panel);
    if (anchorPos >= 0 && panelPos >= 0) {
      const [start, end] = anchorPos < panelPos ? [anchorPos, panelPos] : [panelPos, anchorPos];
      return orderedVisible.slice(start, end + 1);
    }
    return [panel];
  }
  if (mods.metaKey || mods.ctrlKey) {
    const current = new Set(selectedSet);
    if (current.has(panel) && current.size > 1) current.delete(panel);
    else current.add(panel);
    return orderedVisible.filter((idx) => current.has(idx));
  }
  return [panel];
}

/** Validate a full permutation of `0..totalPanelCount-1`; returns `[]` for natural order or `null` if invalid. */
export function normalizePanelOrder(order: readonly number[], totalPanelCount: number): number[] | null {
  const clean = order.filter((value) => Number.isInteger(value) && value >= 0 && value < totalPanelCount);
  if (clean.length !== totalPanelCount || new Set(clean).size !== totalPanelCount) return null;
  return clean.every((value, idx) => value === idx) ? [] : clean;
}

export const clampPct = (pct: number): number => Math.max(0, Math.min(100, pct));

export function valueToPct(value: number | null | undefined, min: number, max: number, fallback: number): number {
  if (value == null || !Number.isFinite(value) || max <= min) return fallback;
  return clampPct(((value - min) / (max - min)) * 100);
}

export function pctToValue(pct: number, min: number, max: number): number {
  return min + (max - min) * (clampPct(pct) / 100);
}
