/**
 * Pure helpers for per-panel denoise configuration scoping and toggle transitions.
 */

/**
 * A per-panel knob list after an edit of `panel`. Scope "all" writes every entry;
 * panel scope keeps every other panel's value and fills any missing entry with
 * the neutral value, so a stale or short list never broadcasts one panel's edit.
 */
export function scopedKnobValues<T>(
  current: T[] | undefined | null,
  value: T,
  neutral: T,
  count: number,
  panel: number,
  allPanels: boolean,
): T[] {
  if (count <= 0) return [];
  if (allPanels) return new Array<T>(count).fill(value);
  const safePanel = Math.min(Math.max(0, panel), count - 1);
  const values = Array.from({ length: count }, (_, i) => (current && i < current.length) ? current[i] : neutral);
  values[safePanel] = value;
  return values;
}

export type DenoiseToggleUpdate = {
  displayFilter?: string;
  displayFilters?: string[];
};

/**
 * Resolve scalar and per-panel `denoise_modes` updates when toggling denoise ON
 * so `resolvePanelDenoiseKnobs` never stays stuck on `'none'`.
 */
export function resolveToggleDenoiseUpdate(params: {
  nextEnabled: boolean;
  nImages: number;
  selectedIdx: number;
  denoiseScopeAll: boolean;
  denoiseBaseMode: string;
  displayFilters: string[] | undefined | null;
  spatialBins: number[] | undefined | null;
}): DenoiseToggleUpdate {
  const {
    nextEnabled,
    nImages,
    selectedIdx,
    denoiseScopeAll,
    denoiseBaseMode,
    displayFilters,
    spatialBins,
  } = params;
  if (!nextEnabled) return {};

  const count = Math.max(1, nImages || 1);
  const idx = Math.min(Math.max(0, selectedIdx || 0), count - 1);
  const baseMode = denoiseBaseMode || "none";
  const panelMode = displayFilters && idx < displayFilters.length ? (displayFilters[idx] || "none") : "none";
  const panelBin = spatialBins && idx < spatialBins.length ? (spatialBins[idx] || 1) : 1;

  const hasPanelOrScopedConfig = denoiseScopeAll
    ? ((displayFilters?.some((m) => (m || "none") !== "none")) || (spatialBins?.some((b) => (b || 1) > 1)) || baseMode !== "none")
    : (panelMode !== "none" || panelBin > 1 || baseMode !== "none");

  const targetMode = hasPanelOrScopedConfig
    ? (baseMode !== "none" ? baseMode : panelMode)
    : "gaussian";

  const out: DenoiseToggleUpdate = {};
  if (!hasPanelOrScopedConfig) {
    out.displayFilter = "gaussian";
  }

  // Ensure the per-panel `denoise_modes` list reflects the active mode so
  // `resolvePanelDenoiseKnobs` never sees `'none'` when denoise turns ON.
  const needsPerPanelSync = nImages > 0 && targetMode !== "none" && (
    denoiseScopeAll
      ? !displayFilters || displayFilters.length !== count || displayFilters.some((m) => (m || "none") === "none")
      : panelMode === "none"
  );
  if (needsPerPanelSync) {
    out.displayFilters = scopedKnobValues(displayFilters, targetMode, "none", count, idx, denoiseScopeAll);
  }
  return out;
}
