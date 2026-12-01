import type { PanelAnnotationSpec } from "../shared/panelOverlays";

export const SHOW2D_STANDALONE_VIEW_STATE_KEYS = [
  "auto_contrast",
  "cmap",
  "col_markers",
  "contrast_preset",
  "controls_collapsed",
  "denoise",
  "denoise_bin",
  "denoise_bins",
  "denoise_enabled",
  "denoise_modes",
  "denoise_scope",
  "denoise_sigma",
  "denoise_sigmas",
  "diff_mode",
  "diff_reference",
  "fft_metrics",
  "fft_window",
  "frequency_filter",
  "frequency_filter_center",
  "frequency_filter_centers",
  "frequency_filter_cutoff",
  "frequency_filter_cutoffs",
  "frequency_filter_enabled",
  "frequency_filter_modes",
  "frequency_filter_scope",
  "frequency_filter_width",
  "frequency_filter_widths",
  "gallery_outer_border_color",
  "gallery_outer_border_px",
  "hidden_page_slots",
  "hidden_panels",
  "image_flips_horizontal",
  "image_flips_vertical",
  "image_rotations",
  "initial_zoom",
  "inter_panel_gap_color",
  "inset_plots",
  "link_contrast",
  "link_pan",
  "link_zoom",
  "log_scale",
  "marker_colors",
  "marker_style",
  "columns",
  "page_idx",
  "panel_annotations",
  "panel_cmaps",
  "panel_frame_indices",
  "panel_gap_px",
  "panel_inner_border_color",
  "panel_inner_border_px",
  "panel_order",
  "panel_overlays",
  "panel_playback_fps",
  "panel_title_font_size",
  "panel_title_spans",
  "panel_title_style",
  "profile_line",
  "roi_active",
  "roi_list",
  "roi_selected_idx",
  "rotation_scope",
  "row_markers",
  "scale_bar_label",
  "scale_bar_length",
  "scale_bar_panels",
  "scale_bar_position",
  "scale_bar_style",
  "show_scale_bar",
  "selected_idx",
  "selected_panels",
  "show_controls",
  "show_denoise",
  "show_fft",
  "show_frequency_filter",
  "show_inset_plots",
  "show_panel_titles",
  "show_stats",
  "show_title",
  "show_zoom_indicator",
  "smooth",
  "starred",
  "value_flip",
  "view_box",
  "vmax",
  "vmaxs",
  "vmin",
  "vmins",
  "zoom_col",
  "zoom_row",
] as const;

export type PanelTitleStyle = Record<string, unknown>;
export type ScaleBarStyle = Record<string, unknown>;
export type MarkerMap = Record<string, string>;
export type AnnotationSelection = { panel: number; annotation: number };
export type AnnotationDragState = {
  panel: number;
  annotation: number;
  startClientX: number;
  startClientY: number;
  panelWidth: number;
  panelHeight: number;
  original: PanelAnnotationSpec;
};
export type Show2DSvgExport = {
  svg: string;
  width: number;
  height: number;
  filename: string;
  scale: number;
};
export type Show2DSvgPreview = Show2DSvgExport & {
  url: string;
  size: number;
};

// Page galleries are normally used as a quick visual sweep, rather than as a
// slow slide show. Keep 2 fps available for careful inspection, but make the
// first-play experience responsive on cached local panels.
export const PAGE_PLAY_FPS_OPTIONS = [1, 2, 4, 8, 12] as const;
export const CONTRAST_PRESETS = [
  { value: "manual", label: "Manual", low: 0, high: 100 },
  { value: "0.5-99.5", label: "0.5–99.5", low: 0.5, high: 99.5 },
  { value: "1-99", label: "1–99", low: 1, high: 99 },
  { value: "2-98", label: "2–98", low: 2, high: 98 },
  { value: "3-97", label: "3–97", low: 3, high: 97 },
  { value: "5-95", label: "5–95", low: 5, high: 95 },
  { value: "10-90", label: "10–90", low: 10, high: 90 },
] as const;
export const IDENTITY_PALETTE = ["#2e7d32", "#c62828", "#d81b60", "#1565c0", "#f9a825", "#6a1b9a"] as const;

// Source pixels a contrast drag may colormap on WebGPU per tick: a 147-panel sheet of 256 px
// frames (9.6 M) or four 1.7k images. Larger previews (a single 4096^2 frame) recolor only the
// canvas pixels on screen instead of allocating a full-resolution bitmap per tick.
export const GPU_PREVIEW_MAX_SOURCE_PIXELS = 12_000_000;
// A WebGPU gallery frame is copied to the panel's 2D canvas once its panel has not been redrawn
// for this long, so a drag, wheel or pan never pays the copy per move.
export const GPU_PANEL_RETAIN_MS = 150;
export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 20;
