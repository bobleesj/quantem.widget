"""Static PNG fallback for Show2D: the saved-notebook preview and its panel plan.

``_static_png_b64`` mirrors the live widget panel for panel (same colormap,
contrast window, zoom crop, overlays, scale bar). ``_static_panel_specs`` and
``_static_overlay_texts`` are the shared plan; tests assert the strings without
OCR-ing the PNG.
"""

import math

import matplotlib.axes
import matplotlib.figure
import matplotlib.patches
import matplotlib.patheffects
import numpy as np

from quantem.widget.colormap import auto_window, colorize_window, display_window
from quantem.widget.render.figure import (
    figure_to_png_b64,
    format_scale_label,
    parse_hex_rgb,
    round_to_nice,
    static_overlay_font,
)
from quantem.widget.utils.array import bin2d
from quantem.widget.utils.ui import PANEL_WIDTHS

_IDENTITY_PALETTE = ("#2e7d32", "#c62828", "#d81b60", "#1565c0", "#f9a825", "#6a1b9a")


def _panel_line_color(widget, panel: int) -> str:
    """Inset-curve color of one panel: its marker color, else the identity palette entry."""
    if panel < len(widget.marker_colors) and widget.marker_colors[panel]:
        return str(widget.marker_colors[panel])
    return _IDENTITY_PALETTE[panel % len(_IDENTITY_PALETTE)]


class Show2DStaticPng:
    """Mixin: the matplotlib static preview and the panel plan behind it."""

    _SEQUENTIAL_CMAPS = frozenset({"inferno", "viridis", "plasma", "magma", "hot", "gray", "turbo"})

    def _gallery_export_chrome(self) -> dict[str, int | float | str]:
        """Resolved gallery chrome (gaps, borders) for exports and previews."""
        gap_color = str(self.inter_panel_gap_color or "")
        return {
            "panel_gap_px": max(0, int(self.panel_gap_px)),
            "inter_panel_gap_color": gap_color,
            "gallery_outer_border_px": max(0, int(self.gallery_outer_border_px)),
            "gallery_outer_border_color": str(self.gallery_outer_border_color or gap_color),
            "panel_inner_border_px": max(0.0, float(self.panel_inner_border_px)),
            "panel_inner_border_color": str(self.panel_inner_border_color or "#d0d0d0"),
        }

    @staticmethod
    def _format_stat(value: float) -> str:
        """Format a statistic like the widget's stats row (JS ``formatNumber``)."""
        if value == 0:
            return "0"
        if abs(value) >= 1000 or abs(value) < 0.01:
            mantissa, exponent = f"{value:.2e}".split("e")
            return f"{mantissa}e{int(exponent):+d}"
        return f"{value:.2f}"

    def _resolve_panel_display_ranges(self, frames: list[np.ndarray]) -> list[tuple[float, float]]:
        """Per-panel ``(vmin, vmax)`` in display space, mirroring ``js/show2d/index.tsx``."""
        n_frames = len(frames)
        is_rgb = list(self.is_rgb)
        gray = [i for i in range(n_frames) if not is_rgb[i]]
        has_absolute = self.vmin is not None and self.vmax is not None
        panel_vmins = list(self.vmins) if self.vmins else [None] * n_frames
        panel_vmaxs = list(self.vmaxs) if self.vmaxs else [None] * n_frames
        has_panel_range = [panel_vmins[i] is not None and panel_vmaxs[i] is not None for i in range(n_frames)]

        base_ranges: list[tuple[float, float]] = []
        for i, frame in enumerate(frames):
            if is_rgb[i]:
                base_ranges.append((0.0, 1.0))
                continue
            if has_panel_range[i]:
                lo, hi = (-panel_vmaxs[i], -panel_vmins[i]) if self.value_flip else (panel_vmins[i], panel_vmaxs[i])
            elif has_absolute:
                lo, hi = (-self.vmax, -self.vmin) if self.value_flip else (self.vmin, self.vmax)
            else:
                display_frame = -frame if self.value_flip else frame
                lo, hi = display_frame.min(), display_frame.max()
            base_ranges.append(display_window(lo, hi, self.log_scale))

        linked_shared = self.link_contrast and len(gray) >= 2 and not has_absolute and not any(has_panel_range)
        shared_base = (min(base_ranges[i][0] for i in gray), max(base_ranges[i][1] for i in gray)) if linked_shared else None
        use_auto = self.auto_contrast and not has_absolute
        auto_ranges: list[tuple[float, float]] = []
        shared_auto = None
        if use_auto:
            auto_ranges = [
                base_ranges[i] if (has_panel_range[i] or is_rgb[i]) else auto_window(-frame if self.value_flip else frame, self.log_scale)
                for i, frame in enumerate(frames)
            ]
            if linked_shared:
                shared_auto = (min(auto_ranges[i][0] for i in gray), max(auto_ranges[i][1] for i in gray))
        return [
            (0.0, 1.0) if is_rgb[i]
            else (shared_auto if linked_shared else auto_ranges[i]) if (use_auto and not has_panel_range[i])
            else (shared_base if linked_shared else base_ranges[i])
            for i in range(n_frames)
        ]

    def _static_panel_rgb(
        self,
        frame: np.ndarray,
        vmin: float,
        vmax: float,
        cmap_name: str,
        *,
        apply_log: bool | None = None,
    ) -> np.ndarray:
        """Colormap one panel exactly as the live widget maps pixels to colors."""
        return colorize_window(frame, vmin, vmax, cmap_name, log_scale=self.log_scale if apply_log is None else apply_log)

    def _static_panel_specs(self) -> list[dict]:
        """Panel plan for the static PNG, mirroring the live widget's layout."""
        frames_source = self._display_data if self._display_data is not None else self._data
        if frames_source is None or len(frames_source) == 0:
            return []
        frames = list(frames_source)
        ranges = self._resolve_panel_display_ranges(frames)
        fmt = self._format_stat
        stats_line = lambda mean, lo, hi, std: f"Mean {fmt(mean)}   Min {fmt(lo)}   Max {fmt(hi)}   Std {fmt(std)}"

        specs: list[dict] = []
        display_rgb = self._display_rgb or [None] * len(frames)
        is_gallery = self.n_images > 1 or (self.n_pages > 1 and self.panels_per_page > 0)
        for i in self._visible_panels():
            panel_rgb = display_rgb[i]
            flip_val = self.value_flip and panel_rgb is None
            raw_frame = self._flipped(panel_rgb if panel_rgb is not None else frames[i], i)
            s_mean = -self.stats_mean[i] if flip_val else self.stats_mean[i]
            s_min = -self.stats_max[i] if flip_val else self.stats_min[i]
            s_max = -self.stats_min[i] if flip_val else self.stats_max[i]
            specs.append({
                "frame": -raw_frame if flip_val else raw_frame,
                "rgb": panel_rgb is not None,
                "vmin": ranges[i][0],
                "vmax": ranges[i][1],
                "cmap": self._panel_cmap_for_index(i),
                "apply_log": self.log_scale and panel_rgb is None,
                "label": self._panel_title_for_index(i) if is_gallery and self.show_panel_titles else "",
                "stats": stats_line(s_mean, s_min, s_max, self.stats_std[i]),
                "panel_index": i,
            })
        if self.diff_mode and len(frames) >= 2:
            reference = int(self.diff_reference)
            ref_cmap = self._panel_cmap_for_index(reference)
            diff_cmap = "RdBu" if ref_cmap in self._SEQUENTIAL_CMAPS else ref_cmap
            for other in range(len(frames)):
                if other == reference or (other < len(self.is_rgb) and self.is_rgb[other]):
                    continue
                diff = (-frames[reference] - (-frames[other])) if self.value_flip else (frames[reference] - frames[other])
                half_range = float(max(abs(float(diff.min())), abs(float(diff.max())))) or 1.0
                label = "Diff (A − B)" if len(frames) == 2 else f"Diff (#{reference + 1} − #{other + 1})"
                specs.append({
                    "frame": diff,
                    "vmin": -half_range,
                    "vmax": half_range,
                    "cmap": diff_cmap,
                    "apply_log": False,
                    "label": label if self.show_panel_titles else "",
                    "stats": stats_line(float(diff.mean()), float(diff.min()), float(diff.max()), float(diff.std())),
                    "panel_index": other,
                })
        return specs

    def _flipped(self, frame: np.ndarray, panel: int) -> np.ndarray:
        """``frame`` (gray or RGB) mirrored as the browser mirrors the panel; views, no copy."""
        if panel < len(self.image_flips_vertical) and self.image_flips_vertical[panel]:
            frame = frame[::-1]
        if panel < len(self.image_flips_horizontal) and self.image_flips_horizontal[panel]:
            frame = frame[:, ::-1]
        return frame

    def _panel_cmap_for_index(self, panel: int) -> str:
        """Return a panel-specific colormap or the widget fallback colormap."""
        if 0 <= int(panel) < len(self.panel_cmaps) and self.panel_cmaps[int(panel)]:
            return str(self.panel_cmaps[int(panel)])
        return str(self.cmap)

    def _static_roi_items(self) -> list[dict[str, object]]:
        """Return visible ROI dictionaries with defaults for static rendering."""
        if not self.roi_active:
            return []
        defaults = {
            "shape": "circle", "row": float(self.height) / 2.0, "col": float(self.width) / 2.0,
            "radius": 10.0, "radius_inner": 5.0, "width": 20.0, "height": 20.0,
            "line_width": 2.0, "color": "#4fc3f7", "visible": True,
        }
        return [
            {**defaults, **roi} for roi in self.roi_list
            if isinstance(roi, dict) and roi.get("visible", True) is not False
        ]

    @staticmethod
    def _static_roi_extent(roi: dict[str, object]) -> tuple[float, float]:
        """Return ROI half-height and half-width in source pixels."""
        if str(roi.get("shape", "circle")).lower() == "rectangle":
            return max(1.0, float(roi.get("height", 20.0)) / 2.0), max(1.0, float(roi.get("width", 20.0)) / 2.0)
        radius = max(1.0, float(roi.get("radius", 10.0)))
        return radius, radius

    @staticmethod
    def _static_roi_crop_slices(
        roi: dict[str, object],
        height: int,
        width: int,
        *,
        half_shape: tuple[float, float],
    ) -> tuple[slice, slice]:
        """Crop around an ROI for the saved-notebook zoom panel."""
        half_h, half_w = half_shape
        crop_h = max(1, int(math.ceil(2.0 * max(2.0, half_h * 1.08))))
        crop_w = max(1, int(math.ceil(2.0 * max(2.0, half_w * 1.08))))
        row0 = min(max(0, int(round(float(roi.get("row", height / 2.0)) - crop_h / 2.0))), max(0, height - crop_h))
        col0 = min(max(0, int(round(float(roi.get("col", width / 2.0)) - crop_w / 2.0))), max(0, width - crop_w))
        return slice(row0, min(height, row0 + crop_h)), slice(col0, min(width, col0 + crop_w))

    def _static_roi_zoom_specs(self, specs: list[dict]) -> list[dict]:
        """Build one right-side zoom panel per visible ROI."""
        if len(specs) != 1 or len(self._visible_panels()) != 1 or self.diff_mode:
            return []
        rois = self._static_roi_items()
        if not rois:
            return []
        source = specs[0]
        frame = source["frame"]
        half = max(max(h, w) for h, w in (self._static_roi_extent(roi) for roi in rois))
        zooms: list[dict] = []
        for idx, roi in enumerate(rois, start=1):
            rows, cols = self._static_roi_crop_slices(roi, frame.shape[0], frame.shape[1], half_shape=(half, half))
            zoom_roi = {
                **roi,
                "row": float(roi.get("row", 0.0)) - rows.start,
                "col": float(roi.get("col", 0.0)) - cols.start,
            }
            zooms.append({
                **source, "frame": frame[rows, cols], "label": f"ROI {idx} zoom", "stats": "",
                "roi_items": [zoom_roi], "roi_zoom_panel": True,
                "source_crop": (rows.start, cols.start, rows.stop, cols.stop),
            })
        return zooms

    def _static_view_window(self, height: int, width: int) -> tuple[int, int, int, int]:
        """Image rows and columns the live panel shows, ``(row0, row1, col0, col1)``; it may run past the image."""
        if len(self.view_box) == 4:
            row0, row1, col0, col1 = (float(value) for value in self.view_box)
            top, left = math.floor(row0), math.floor(col0)
            return top, max(top + 1, math.ceil(row1)), left, max(left + 1, math.ceil(col1))
        zoom = min(max(float(self.initial_zoom) or 1.0, 0.5), 20.0)
        rows, cols = max(1, math.floor(height / zoom + 0.5)), max(1, math.floor(width / zoom + 0.5))
        center_row = height / 2 if self.zoom_row is None else float(self.zoom_row)
        center_col = width / 2 if self.zoom_col is None else float(self.zoom_col)
        top, left = math.floor(center_row - rows / 2), math.floor(center_col - cols / 2)
        return top, top + rows, left, left + cols

    def _spec_window(self, spec: dict) -> tuple[int, int, int, int]:
        """The view window of one planned panel; an ROI zoom panel is already its own crop and shows whole."""
        height, width = spec["frame"].shape[:2]
        return (0, height, 0, width) if spec.get("roi_zoom_panel") else self._static_view_window(height, width)

    def _static_window_rgb(self, spec: dict, window: tuple[int, int, int, int], factor: int) -> np.ndarray:
        """uint8 RGB of one panel's view window, area-binned by ``factor``."""
        frame = spec["frame"]
        height, width = frame.shape[:2]
        row0, row1, col0, col1 = window
        out_rows, out_cols = max(1, (row1 - row0) // factor), max(1, (col1 - col0) // factor)
        canvas = np.zeros((out_rows, out_cols, 3), dtype=np.uint8)
        inside = frame[max(0, row0):min(height, row1), max(0, col0):min(width, col1)]
        if inside.shape[0] < factor or inside.shape[1] < factor:
            return canvas
        if spec.get("rgb"):
            binned = np.stack([bin2d(inside[..., channel], factor) for channel in range(3)], axis=-1)
            rgb = (np.clip(binned, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            rgb = self._static_panel_rgb(bin2d(inside, factor), spec["vmin"], spec["vmax"], spec["cmap"],
                                         apply_log=spec["apply_log"])
        if rgb.shape[:2] == (out_rows, out_cols):
            return rgb
        top, left = (max(0, row0) - row0) // factor, (max(0, col0) - col0) // factor
        rows, cols = min(rgb.shape[0], out_rows - top), min(rgb.shape[1], out_cols - left)
        canvas[top:top + rows, left:left + cols] = rgb[:rows, :cols]
        return canvas

    def _static_canvas_css_px(self) -> float:
        """CSS width of the live panel canvas, matching ``js/show2d/index.tsx``."""
        return float(self.panel_width_px) if self.panel_width_px > 0 else float(PANEL_WIDTHS["medium"])

    def _static_overlay_texts(
        self,
        specs: list[dict] | None = None,
        *,
        css_px: float | None = None,
    ) -> list[tuple[str, str, str, float]]:
        """Per-panel overlay strings ``(label, zoom_text, bar_text, bar_px)``, mirroring ``js/figure.ts``."""
        specs = self._static_panel_specs() if specs is None else specs
        css_px = self._static_canvas_css_px() if css_px is None else css_px
        zoom = min(max(float(self.initial_zoom) or 1.0, 0.5), 20.0)
        zoom_text = f"{zoom:.1f}×" if self.show_zoom_indicator else ""
        calibrated = self.pixel_size > 0
        pixel_size, unit = (self.pixel_size, self.pixel_unit) if calibrated else (1.0, "px")
        bar_panels = {int(panel) for panel in self.scale_bar_panels}
        texts: list[tuple[str, str, str, float]] = []
        for spec in specs:
            panel_index = int(spec.get("panel_index", len(texts)))
            if not self.show_scale_bar or (bar_panels and panel_index not in bar_panels):
                texts.append((spec["label"], zoom_text, "", 0.0))
                continue
            full_w = spec["frame"].shape[1]
            if spec.get("roi_zoom_panel"):
                effective_zoom = css_px / full_w
            elif len(self.view_box) == 4:
                effective_zoom = css_px / (float(self.view_box[3]) - float(self.view_box[2]))
            else:
                effective_zoom = zoom * css_px / full_w
            nice = (
                float(self.scale_bar_length)
                if self.scale_bar_length is not None and float(self.scale_bar_length) > 0
                else round_to_nice(60.0 / effective_zoom * pixel_size)
            )
            bar_px = nice / pixel_size * effective_zoom
            label = str(self.scale_bar_label or "") or format_scale_label(nice, unit)
            texts.append((spec["label"], zoom_text, label, bar_px))
        return texts

    @staticmethod
    def _draw_static_roi(
        ax: matplotlib.axes.Axes,
        roi: dict[str, object],
        *,
        source_rows: slice,
        source_cols: slice,
        bin_h: int,
        bin_w: int,
        points_per_css_px: float,
    ) -> None:
        """Draw one ROI in the saved PNG's image-pixel coordinate system."""
        scale_y = bin_h / max(1, source_rows.stop - source_rows.start)
        scale_x = bin_w / max(1, source_cols.stop - source_cols.start)
        center_x = (float(roi.get("col", 0.0)) - source_cols.start) * scale_x - 0.5
        center_y = (float(roi.get("row", 0.0)) - source_rows.start) * scale_y - 0.5
        if center_x < -bin_w or center_x > 2 * bin_w or center_y < -bin_h or center_y > 2 * bin_h:
            return
        line_width = max(1.0, float(roi.get("line_width", 2.0))) * points_per_css_px
        outline = {
            "fill": False,
            "edgecolor": parse_hex_rgb(str(roi.get("color") or "#4fc3f7")),
            "linewidth": line_width,
            "path_effects": [matplotlib.patheffects.withStroke(
                linewidth=line_width + 1.5 * points_per_css_px, foreground=(0, 0, 0, 0.65),
            )],
        }
        shape = str(roi.get("shape", "circle")).lower()
        if shape in {"rectangle", "square"}:
            if shape == "rectangle":
                half_h = max(1.0, float(roi.get("height", 20.0)) / 2.0) * scale_y
                half_w = max(1.0, float(roi.get("width", 20.0)) / 2.0) * scale_x
            else:
                radius = max(1.0, float(roi.get("radius", 10.0)))
                half_h, half_w = radius * scale_y, radius * scale_x
            ax.add_patch(matplotlib.patches.Rectangle((center_x - half_w, center_y - half_h), 2 * half_w, 2 * half_h, **outline))
            return
        radius = max(1.0, float(roi.get("radius", 10.0)))
        ax.add_patch(matplotlib.patches.Ellipse((center_x, center_y), 2 * radius * scale_x, 2 * radius * scale_y, **outline))
        if shape == "annular":
            inner = max(0.5, float(roi.get("radius_inner", 5.0)))
            ax.add_patch(matplotlib.patches.Ellipse((center_x, center_y), 2 * inner * scale_x, 2 * inner * scale_y, linestyle="--", **outline))

    def _draw_static_inset_plot(
        self,
        ax: matplotlib.axes.Axes,
        spec: dict[str, object],
        *,
        panel_index: int,
        line_color: str,
    ) -> None:
        """Draw a compact per-panel calibration curve in the saved PNG."""
        if not spec:
            return
        x_values = np.asarray(spec.get("x"), dtype=float).ravel()
        y_values = np.asarray(spec.get("y"), dtype=float).ravel()
        finite = np.isfinite(x_values) & np.isfinite(y_values) if x_values.size == y_values.size else np.array([], dtype=bool)
        if finite.sum() < 2:
            return
        x_values, y_values = x_values[finite], y_values[finite]

        def _bounds(key: str, values: np.ndarray) -> tuple[float, float]:
            lo, hi = (float(v) for v in spec.get(key, (float(values.min()), float(values.max()))))
            if hi <= lo:
                pad = max(1.0, abs(lo) * 0.05)
                return lo - pad, hi + pad
            return lo, hi

        xlim, ylim = _bounds("xlim", x_values), _bounds("ylim", y_values)
        position = str(spec.get("position", "bottom-right"))
        box_w = min(0.62, max(0.18, min(0.55, float(spec.get("size", 0.31)))))
        box_h = min(0.55, float(spec.get("height", box_w * 0.68)))
        if "box" in spec:
            left, top, width, height = (float(v) for v in spec["box"])
            box_w, box_h = max(0.05, min(0.95, width)), max(0.05, min(0.95, height))
            box_x, box_y = max(0.0, min(1.0 - box_w, left)), max(0.0, min(1.0 - box_h, 1.0 - top - box_h))
        else:
            margin_x, margin_y = (max(0.0, min(0.45, float(v) / 300.0)) for v in spec.get("margin", (12.0, 12.0)))
            box_x = (1.0 - box_w - margin_x) if "right" in position else (0.5 - box_w / 2) if "center" in position else margin_x
            box_y = (margin_y + 0.08) if "bottom" in position else (0.5 - box_h / 2) if "center" in position else (1.0 - box_h - margin_y)
            if self.show_scale_bar and position == "bottom-right":
                box_y += 0.10
        inset = ax.inset_axes([box_x, box_y, box_w, box_h])
        bg_alpha = max(0.0, min(1.0, float(spec.get("background_alpha", 0.68))))
        inset.set_facecolor(spec.get("background") or (0.04, 0.05, 0.07, bg_alpha))
        border_w = max(0.0, min(6.0, float(spec.get("border_width", 1.0)))) * 0.6
        for spine in inset.spines.values():
            spine.set_color(spec.get("border_color") or (1, 1, 1, 0.35))
            spine.set_linewidth(border_w)
        inset.plot(x_values, y_values, color=spec.get("color") or line_color,
                   linewidth=max(1.4, float(spec.get("line_width", 2.0))), solid_capstyle="round")
        if "point" in spec:
            point = np.asarray(spec["point"], dtype=float).ravel()
            if point.size == 2 and np.isfinite(point).all():
                inset.scatter([point[0]], [point[1]], s=18, color=spec.get("point_color") or "white",
                              edgecolor="black", linewidth=0.4, zorder=5)
        inset.set(xlim=xlim, ylim=ylim)
        tick_size = max(4.0, min(12.0, float(spec.get("tick_font_size", 4.5))))
        label_size = max(4.0, min(14.0, float(spec.get("label_font_size", 4.5))))
        legend_size = max(4.0, min(14.0, float(spec.get("legend_font_size", 5.5))))
        text_color = spec.get("text_color") or "white"
        tick_color = spec.get("tick_color") or (1, 1, 1, 0.72)
        if spec.get("show_ticks", False):
            inset.set_xticks([float(t) for t in spec["xticks"]] if "xticks" in spec else [xlim[0], xlim[1]])
            inset.set_yticks([float(t) for t in spec["yticks"]] if "yticks" in spec else [ylim[0], ylim[1]])
            inset.tick_params(axis="both", colors=tick_color, labelsize=tick_size, length=1.5, width=0.4, pad=1)
        else:
            inset.set_xticks([])
            inset.set_yticks([])
        if spec.get("title"):
            inset.set_title(str(spec["title"]), color=text_color, fontsize=legend_size, pad=1.5, weight="bold")
        if spec.get("xlabel"):
            inset.set_xlabel(str(spec["xlabel"]), color=tick_color, fontsize=label_size, labelpad=0.5)
        if spec.get("ylabel"):
            inset.set_ylabel(str(spec["ylabel"]), color=tick_color, fontsize=label_size, labelpad=0.5)
        for text_key, pos_key, color in (
            ("legend", "legend_position", spec.get("text_color") or spec.get("color") or line_color),
            ("annotation", "annotation_position", text_color),
        ):
            if spec.get(text_key):
                text_pos = str(spec.get(pos_key, "top-left" if text_key == "legend" else "top-right"))
                inset.text(
                    0.96 if "right" in text_pos else 0.04,
                    0.07 if "top" in text_pos else 0.93,
                    str(spec[text_key]),
                    transform=inset.transAxes,
                    ha="right" if "right" in text_pos else "left",
                    va="top" if "top" in text_pos else "bottom",
                    color=color, fontsize=legend_size, weight="bold",
                    path_effects=[matplotlib.patheffects.withStroke(linewidth=0.8, foreground=(0, 0, 0, 0.7))],
                )
        if spec.get("show_panel_index", False):
            inset.text(0.98, 0.03, str(panel_index + 1), transform=inset.transAxes,
                       ha="right", va="bottom", color=(1, 1, 1, 0.42), fontsize=4.0)

    def _static_png_b64(self, *, max_px: int = 512, dpi: int = 160) -> str | None:
        """Base64 PNG of all panels mirroring the live widget for saved-notebook fallback."""
        specs = self._static_panel_specs()
        if not specs:
            return None
        chrome = self._gallery_export_chrome()
        gap_px, gap_color = chrome["panel_gap_px"], chrome["inter_panel_gap_color"]
        outer_px, outer_color = chrome["gallery_outer_border_px"], chrome["gallery_outer_border_color"]
        panel_border_px, panel_border_color = chrome["panel_inner_border_px"], chrome["panel_inner_border_color"]
        base_roi_items = self._static_roi_items()
        if base_roi_items:
            specs = [{**spec, "roi_items": base_roi_items} for spec in specs]
            if len(specs) == 1:
                specs.extend(self._static_roi_zoom_specs(specs))
        n_panels = len(specs)
        max_px = max(160, min(max_px, int((2_000_000 / n_panels) ** 0.5)))
        css_w = self._static_canvas_css_px()
        overlays = self._static_overlay_texts(specs, css_px=css_w)
        has_roi_zoom = any(bool(spec.get("roi_zoom_panel")) for spec in specs)
        columns = min(n_panels, 4) if has_roi_zoom else max(1, min(self.columns, n_panels))
        nrows = (n_panels + columns - 1) // columns
        windows = [self._spec_window(spec) for spec in specs]
        aspect = (windows[0][1] - windows[0][0]) / (windows[0][3] - windows[0][2])
        gap_frac, outer_frac = gap_px / css_w, outer_px / css_w
        cell_w_in = max_px / dpi
        cell_h_in, gap_in, outer_in = cell_w_in * aspect, gap_frac * cell_w_in, outer_frac * cell_w_in
        fig_w_in = columns * cell_w_in + (columns - 1) * gap_in + 2 * outer_in
        fig_h_in = nrows * cell_h_in + (nrows - 1) * gap_in + 2 * outer_in
        fig = matplotlib.figure.Figure(figsize=(fig_w_in, fig_h_in))
        bg_color = outer_color if outer_px > 0 and outer_color else gap_color if gap_px > 0 and gap_color else "white"
        fig.patch.set_facecolor(bg_color)
        left = outer_in / fig_w_in if fig_w_in > 0 else 0.0
        bottom = outer_in / fig_h_in if fig_h_in > 0 else 0.0
        right, top = 1.0 - left, 1.0 - bottom
        if gap_px > 0 and gap_color:
            fig.patches.append(matplotlib.patches.Rectangle(
                (left, bottom), max(0.0, right - left), max(0.0, top - bottom),
                transform=fig.transFigure, facecolor=gap_color, edgecolor="none", zorder=-10,
            ))
        grid = fig.add_gridspec(nrows, columns, wspace=gap_frac, hspace=gap_frac / aspect,
                                left=left, right=right, bottom=bottom, top=top)
        font_family = static_overlay_font()
        points_per_css_px = (max_px / css_w) * 72.0 / dpi
        stroke = [matplotlib.patheffects.withStroke(linewidth=1.5 * points_per_css_px, foreground=(0, 0, 0, 0.8))]
        for idx, (spec, window, (label, zoom_text, bar_text, bar_css)) in enumerate(zip(specs, windows, overlays)):
            ax = fig.add_subplot(grid[idx // columns, idx % columns])
            ax.axis("off")
            row0, row1, col0, col1 = window
            rgb = self._static_window_rgb(spec, window, factor=max(1, math.ceil(max(row1 - row0, col1 - col0) / max_px)))
            ax.imshow(rgb, interpolation="nearest")
            bin_h, bin_w = rgb.shape[:2]
            ax.set(xlim=(-0.5, bin_w - 0.5), ylim=(bin_h - 0.5, -0.5))
            if panel_border_px > 0:
                ax.add_patch(matplotlib.patches.Rectangle(
                    (-0.5, -0.5), bin_w, bin_h, facecolor="none", edgecolor=panel_border_color,
                    linewidth=panel_border_px * points_per_css_px, joinstyle="miter",
                ))
            for roi in spec.get("roi_items", []):
                self._draw_static_roi(ax, roi, source_rows=slice(row0, row1), source_cols=slice(col0, col1),
                                      bin_h=bin_h, bin_w=bin_w, points_per_css_px=points_per_css_px)
            css_h = css_w * bin_h / bin_w
            data_px_per_css_px = bin_w / css_w
            css_xy = lambda x_css, y_css: (x_css * data_px_per_css_px - 0.5, y_css * data_px_per_css_px - 0.5)
            if label:
                title_px = max(8, int(self.panel_title_font_size or 11))
                ax.text(*css_xy(css_w / 2, 6), label, color=(1, 1, 1, 0.95),
                        fontsize=title_px * points_per_css_px, fontweight="bold",
                        fontfamily=font_family, ha="center", va="top", path_effects=stroke)
            if self.show_scale_bar:
                scale_left = self.scale_bar_position == "bottom-left"
                bar_x = 12 if scale_left else css_w - bar_css - 12
                bar_y = css_h - 12
                ax.add_patch(matplotlib.patches.Rectangle(
                    css_xy(bar_x, bar_y), bar_css * data_px_per_css_px, 5 * data_px_per_css_px,
                    facecolor="white", edgecolor="none"))
                ax.text(*css_xy(bar_x + bar_css / 2, bar_y - 4), bar_text, color="white",
                        fontsize=16 * points_per_css_px, fontfamily=font_family, ha="center", va="bottom", path_effects=stroke)
                if self.show_zoom_indicator:
                    zoom_x, zoom_ha = (css_w - 12, "right") if scale_left else (12, "left")
                    ax.text(*css_xy(zoom_x, css_h - 7), zoom_text, color="white",
                            fontsize=16 * points_per_css_px, fontfamily=font_family, ha=zoom_ha, va="bottom", path_effects=stroke)
            panel_index = int(spec.get("panel_index", idx))
            if panel_index < len(self.inset_plots):
                self._draw_static_inset_plot(ax, self.inset_plots[panel_index], panel_index=panel_index,
                                             line_color=_panel_line_color(self, panel_index))
        return figure_to_png_b64(fig, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.05)
