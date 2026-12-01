"""Show1D exports: the standalone HTML page, the matplotlib figure and the saved-notebook preview.

The HTML export keeps every trace sample exact; ``image_bin`` only mean-bins
the linked 2D panels (snapshots, profile image) and rescales their calibration
so a smaller file stays physically correct.
"""

import base64
import io
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
from matplotlib.figure import Figure

from quantem.widget.export import export_slug

class Show1DExport:
    """Mixin over ``HtmlExportMixin``: Show1D's export options, clone, figure and preview."""

    _HTML_IMAGE_BINS = (1, 2, 4, 8)

    def export_html(self, path: str | pathlib.Path | None = None, *, title: str | None = None,
                    image_bin: int | None = None) -> pathlib.Path:
        """Write a kernel-free interactive HTML viewer that opens with no network.

        The traces are float32 and small, so they stay exact: ``image_bin`` of
        2, 4 or 8 mean-bins only the linked snapshot and profile images.
        """
        return self._write_export_and_report(path, title=title, **self._html_export_choice("full", image_bin))

    def _export_mode_label(self, image_bin: int = 1) -> str:
        """How the export packed the data, for the toolbar status line."""
        return "full float32" + (f", image bin {image_bin}x" if image_bin > 1 else "")

    def _default_html_export_path(self, *, image_bin: int = 1) -> pathlib.Path:
        """``<title>_<traces>x<points>[_image_binN]_single.html`` in the working directory."""
        suffix = f"_image_bin{image_bin}" if image_bin > 1 else ""
        return pathlib.Path.cwd() / f"{export_slug(self.title, 'show1d')}_{self.n_traces}x{self.n_points}{suffix}_single.html"

    def _clone_for_html_export(self, *, image_bin: int = 1) -> Self:
        """An export-only copy: same traces and view state, linked images mean-binned by ``image_bin``.

        The clone embeds everything (``_save_state``), paints with the offline
        theme and has no export button, since there is no kernel
        behind the exported page.
        """
        clone = type(self)(
            self._data.copy(),
            x=None if self._x is None else self._x.copy(),
            labels=list(self.labels),
            title=self.title,
        )
        clone._snapshots = [_bin_image(snap, image_bin) for snap in self._snapshots]
        clone.snapshot_iterations = list(self.snapshot_iterations)
        clone.snapshot_labels = list(self.snapshot_labels)
        clone.snapshot_image_labels = list(self.snapshot_image_labels)
        clone.snapshot_group_indices = list(self.snapshot_group_indices)
        clone.snapshot_group_iterations = list(self.snapshot_group_iterations)
        clone.snapshot_group_labels = list(self.snapshot_group_labels)
        clone.n_snapshot_groups = self.n_snapshot_groups
        clone._update_snapshot_bytes()
        clone.load_state_dict(self.state_dict())
        if self._profile_image is not None:
            clone._set_profile_image(_bin_image(self._profile_image, image_bin))
            clone.profile_line = _scale_line(self.profile_line, image_bin)
            clone.profile_width = max(1, math.ceil(self.profile_width / image_bin))
        if self.pixel_size > 0:
            clone.pixel_size = self.pixel_size * image_bin
        clone.snapshot_real_space_center = [value / image_bin for value in self.snapshot_real_space_center]
        clone.snapshot_fft_center = [value / image_bin for value in self.snapshot_fft_center]
        clone.snapshot_profile_line = _scale_line(self.snapshot_profile_line, image_bin)
        clone._save_state = True
        clone._export_light = True
        clone.export_enabled = False
        return clone

    def _render_matplotlib_figure(
        self, *, figsize: tuple[float, float], dpi: int, traces: np.ndarray,
        stride: int, linewidth: float, colors, legend_fontsize: float,
        title_text: str, show_grid: bool, tick_labelsize: float | None = None,
    ) -> Figure:
        x_values = self._effective_x()
        fig = Figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111)
        for trace in range(len(traces)):
            label = self.labels[trace] if trace < len(self.labels) and self.labels[trace].strip() else None
            ax.plot(
                x_values[::stride],
                traces[trace][::stride],
                color=colors[trace] if colors is not None else None,
                label=label,
                linewidth=linewidth,
            )
        if self.log_scale:
            ax.set_yscale("log")
        if show_grid:
            ax.grid(True, alpha=0.3, linestyle="--")
        if title_text:
            ax.set_title(title_text, fontsize=9 if tick_labelsize is not None else None)
        xlabel = self.x_label + (f" ({self.x_unit})" if self.x_label and self.x_unit else self.x_unit) if tick_labelsize is None else self.x_label
        ylabel = self.y_label + (f" ({self.y_unit})" if self.y_label and self.y_unit else self.y_unit) if tick_labelsize is None else self.y_label
        label_kw = {"fontsize": 8} if tick_labelsize is not None else {}
        if xlabel:
            ax.set_xlabel(xlabel, **label_kw)
        if ylabel:
            ax.set_ylabel(ylabel, **label_kw)
        if tick_labelsize is not None:
            ax.tick_params(labelsize=tick_labelsize)
            if any(line.get_label() and not line.get_label().startswith("_") for line in ax.lines):
                ax.legend(fontsize=legend_fontsize, loc="best")
        elif self.show_legend and self.n_traces > 1:
            ax.legend(fontsize=legend_fontsize, framealpha=0.8)
        fig.tight_layout()
        return fig

    def save_image(self, path: str | pathlib.Path, *, format: str | None = None, dpi: int = 150) -> pathlib.Path:
        """Save a publication-style PNG or PDF line figure of the traces."""
        out = pathlib.Path(path)
        fmt = (format or out.suffix.lstrip(".") or "png").lower()
        if fmt not in {"png", "pdf"}:
            raise ValueError(f"Unsupported format {fmt!r}. Use 'png' or 'pdf'.")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig = self._render_matplotlib_figure(
            figsize=(6, 3.5),
            dpi=dpi,
            traces=self._data[:self.n_traces],
            stride=1,
            linewidth=self.line_width,
            colors=self.colors,
            legend_fontsize=8,
            title_text=self.title if self.show_title and self.title else "",
            show_grid=self.show_grid,
        )
        fig.savefig(out, format=fmt, bbox_inches="tight")
        return out

    def _static_png_b64(self, max_px: int = 512) -> str | None:
        """Matplotlib render of the traces for the saved-notebook preview."""
        if self._data.size == 0:
            return None
        traces = np.atleast_2d(self._data)
        fig = self._render_matplotlib_figure(
            figsize=(max_px / 100.0, max_px * 0.62 / 100.0),
            dpi=100,
            traces=traces[:8],
            stride=max(1, traces.shape[1] // 4096),
            linewidth=1.0,
            colors=None,
            legend_fontsize=7,
            title_text=self.title or "",
            show_grid=False,
            tick_labelsize=7,
        )
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def _bin_image(image: np.ndarray, factor: int) -> np.ndarray:
    """NaN-aware mean over ``factor`` x ``factor`` blocks; partial edge blocks average what they have."""
    if factor <= 1 or image.size == 0:
        return image.copy()
    height, width = image.shape
    out_height = math.ceil(height / factor)
    out_width = math.ceil(width / factor)
    padded = np.pad(image, ((0, out_height * factor - height), (0, out_width * factor - width)), constant_values=np.nan)
    blocks = padded.reshape(out_height, factor, out_width, factor)
    finite = np.isfinite(blocks)
    sums = np.where(finite, blocks, 0.0).sum(axis=(1, 3), dtype=np.float64)
    counts = finite.sum(axis=(1, 3))
    out = np.full((out_height, out_width), np.nan, dtype=np.float32)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


def _scale_line(points: Sequence[Mapping[str, float]], factor: int) -> list[dict[str, float]]:
    """``{row, col}`` line points divided by ``factor``, so a line drawn on the full image lands on the binned one."""
    return [{"row": float(point["row"]) / factor, "col": float(point["col"]) / factor} for point in points]
