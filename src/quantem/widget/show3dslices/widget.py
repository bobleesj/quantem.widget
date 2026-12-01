"""Show3DSlices: a top slice plus one oblique vertical cut through a 3D volume.

The float32 volume is sent to the browser once; every slice, page and panel
change is re-sliced in JavaScript. Several volumes can share one widget as
panels (``(panel, slices, rows, cols)``) or as pages of comparable volumes
(``(page, panel, slices, rows, cols)`` or a 4D stack with ``page_labels``), all
sharing the same cut geometry, contrast and camera.
"""

import copy
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Self

import numpy as np
import traitlets

from quantem.widget._volume_base import (
    _NATIVE_DTYPES,
    _all_finite,
    _flatten_pages,
    _voxel_size_A,
    _VolumeWidgetBase,
    validate_choice,
    validate_finite_clamped,
)
from quantem.widget.colormap import validate_cmap
from quantem.widget.show3dslices.alignment import estimate_global_slice_alignment

_SLICE_ALIGNMENT_MODES = frozenset({"off", "auto", "manual"})


class Show3DSlices(_VolumeWidgetBase):
    """Linked top-slice and oblique vertical-slice viewer for 3D volumes.

    Parameters
    ----------
    data : array_like or Dataset3d
        ``(slices, rows, cols)`` volume, ``(panel, slices, rows, cols)`` panels, or pages:
        ``(page, panel, slices, rows, cols)``, or ``(page, slices, rows, cols)`` together with
        ``page_labels``. A ``Dataset3d`` supplies title, sampling and units.
    title : str
        Title above the viewer.
    panel_titles : sequence of str, optional
        One title per panel (or per panel slot for pages).
    page_labels : sequence of str, optional
        One label per page. Page switching keeps the slice geometry, zoom and
        display settings so depths compare directly.
    show_title : bool
        Show the title row.
    cmap : str
        Colormap for every panel.
    sampling : float or (slice, row, col), optional
        Voxel sampling for the scale bars, paired with ``units``.
    units : str or sequence of str, optional
        Unit of ``sampling`` (``"A"`` or ``"nm"``); one value applies to every axis.
        Angstrom when omitted.
    show_scale_bar : bool
        Draw calibrated scale bars when a sampling is known.
    slice_stretch : float
        Display stretch of the depth axis, 1 to 50, for volumes with far fewer
        slices than lateral pixels. Default 10.
    view : str
        Opening camera of the 3D view, the same as its buttons: ``"tilted"``
        (default, 70 deg from the beam axis: depth columns upright, top face
        visible), ``"top"`` (down the beam, like the top slice panel) or
        ``"side"`` (side-on, like the oblique panel).
    volume_opacity : float
        Strength of the volume rendering in the 3D view (Vol Strength), 0 to 1. Default 0.6.
    slice_plane_opacity : float
        Opacity of the slice planes drawn in the 3D view, 0 to 1. Default 0.25.
    orthographic : bool
        Orthographic instead of perspective 3D projection. Default False.
    panel_width_px : int
        Display width per panel in CSS pixels; 0 uses the frontend default.
    show_fft : bool
        Show the power spectrum of the active plane.
    fft_window : bool
        Hann-window each plane before its FFT to suppress edge streaks.
    smooth : bool
        Bilinear interpolation when the canvas enlarges a slice. Default False
        paints every data pixel as a sharp block (nearest neighbour).
    auto_contrast : bool
        Percentile contrast (``image_vmin_pct`` to ``image_vmax_pct``); long-tailed
        phase histograms are crushed by the raw min/max. Applies only while
        ``vmin`` and ``vmax`` are both None.
    vmin, vmax : float, optional
        Manual contrast limits, used exactly as given: setting either one turns
        Auto off for the display, so the window is never narrowed to percentiles.
    image_vmin_pct, image_vmax_pct : float
        Percentiles for the automatic contrast window.
    slice_alignment : {"off", "auto", "manual"}
        Display-only global post-alignment. ``"auto"`` estimates one row/col
        shift per slice from adjacent-slice registration, for every panel when
        the widget is built, and each page shows its own; the raw volume is
        never modified.
    dim_labels : list of str, optional
        Names of axes 0, 1, 2; default ``["slice", "row", "col"]``.
    offline : bool
        Pack the volume as uint8 against its global range (256 levels) for
        small standalone HTML, and print one line saying so; ``False`` keeps
        every value exact in the browser: uint8, int8, uint16, int16 and float32
        stay in their own type (no copy in the kernel), other types become float32.
    """

    _esm = pathlib.Path(__file__).parent.parent / "static" / "show3dslices.js"

    col_index = traitlets.CInt(0).tag(sync=True)
    row_index = traitlets.CInt(0).tag(sync=True)
    slice_index = traitlets.CInt(0).tag(sync=True)
    oblique_angle = traitlets.Float(0.0).tag(sync=True)
    oblique_profile_line = traitlets.List(traitlets.Dict(), default_value=[]).tag(sync=True)
    show_crosshair = traitlets.Bool(True).tag(sync=True)
    show_fft = traitlets.Bool(False).tag(sync=True)
    fft_window = traitlets.Bool(False).tag(sync=True)
    fft_colormap = traitlets.Unicode("inferno").tag(sync=True)
    fft_log_scale = traitlets.Bool(False).tag(sync=True)
    fft_auto = traitlets.Bool(True).tag(sync=True)
    smooth = traitlets.Bool(False).tag(sync=True)
    show_slice_planes = traitlets.Bool(True).tag(sync=True)
    plane_visibility = traitlets.List(traitlets.Bool(), default_value=[True, True]).tag(sync=True)
    slice_alignment = traitlets.Unicode("off").tag(sync=True)
    row_shift_px_per_slice = traitlets.Float(0.0).tag(sync=True)
    col_shift_px_per_slice = traitlets.Float(0.0).tag(sync=True)
    slice_alignment_cached = traitlets.Bool(False).tag(sync=True)
    panel_shifts_px_per_slice = traitlets.List(traitlets.Dict(), default_value=[]).tag(sync=True)
    slice_alignment_status = traitlets.Unicode("").tag(sync=True)
    _slice_alignment_request = traitlets.Unicode("").tag(sync=True)
    slice_plane_opacity = traitlets.Float(0.25).tag(sync=True)
    playing = traitlets.Bool(False).tag(sync=True)
    reverse = traitlets.Bool(False).tag(sync=True)
    boomerang = traitlets.Bool(True).tag(sync=True)
    fps = traitlets.Float(30.0).tag(sync=True)
    loop = traitlets.Bool(True).tag(sync=True)
    play_axis = traitlets.Int(0).tag(sync=True)  # 0 slice, 1 oblique plane, 3 both

    _STATE_KEYS = (
        "title", "show_title", "page_idx", "page_labels",
        "active_panel", "panel_titles", "cmap", "log_scale", "auto_contrast", "vmin", "vmax",
        "show_controls", "controls_collapsed", "show_crosshair", "show_fft", "fft_window",
        "fft_colormap", "fft_log_scale", "fft_auto", "orthographic", "smooth", "flip",
        "show_colorbar", "image_vmin_pct", "image_vmax_pct", "show_slice_planes",
        "plane_visibility", "slice_alignment", "row_shift_px_per_slice", "col_shift_px_per_slice",
        "slice_alignment_cached", "panel_shifts_px_per_slice", "volume_opacity", "slice_plane_opacity",
        "voxel_size_A", "show_scale_bar", "slice_stretch", "view", "panel_width_px", "view_state",
        "col_index", "row_index", "slice_index", "oblique_angle", "oblique_profile_line", "fps", "loop",
        "reverse", "boomerang", "play_axis", "dim_labels",
    )

    _validate_cmap = traitlets.validate("cmap", "fft_colormap")(validate_cmap)

    @traitlets.validate("oblique_angle")
    def _validate_oblique_angle(self, proposal: dict) -> float:
        """A vertical plane at angle a is the plane at a + 180, so wrap to [0, 180)."""
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"oblique_angle must be finite, got {value}")
        return value % 180.0

    @traitlets.validate("oblique_profile_line")
    def _validate_oblique_profile_line(self, proposal: dict) -> list[dict[str, float]]:
        """Empty, or exactly two finite ``{"row", "col"}`` endpoints."""
        value = list(proposal["value"])
        if not value:
            return []
        if len(value) != 2:
            raise traitlets.TraitError(f"oblique_profile_line must be [] or two endpoints, got {len(value)}")
        endpoints = [{"row": float(point["row"]), "col": float(point["col"])} for point in value]
        if not all(math.isfinite(point["row"]) and math.isfinite(point["col"]) for point in endpoints):
            raise traitlets.TraitError("oblique_profile_line endpoints must be finite")
        return endpoints

    @traitlets.validate("plane_visibility")
    def _validate_plane_visibility(self, proposal: dict) -> list[bool]:
        """Exactly two flags, ``[top, oblique]``."""
        value = [bool(visible) for visible in proposal["value"]]
        if len(value) != 2:
            raise traitlets.TraitError(f"plane_visibility must have length 2 [top, oblique], got {len(value)}")
        return value

    @traitlets.validate("slice_alignment")
    def _validate_slice_alignment(self, proposal: dict) -> str:
        """``"off"``, ``"auto"`` or ``"manual"`` in any case; an empty value means off."""
        return validate_choice("slice_alignment", _SLICE_ALIGNMENT_MODES, proposal["value"], default="off")

    @traitlets.validate("row_shift_px_per_slice", "col_shift_px_per_slice")
    def _validate_slice_alignment_shift(self, proposal: dict) -> float:
        """A per-slice display shift must be finite, or every shifted slice would vanish."""
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"{proposal['trait'].name} must be finite, got {value}")
        return value

    @traitlets.validate("slice_stretch")
    def _validate_slice_stretch(self, proposal: dict) -> float:
        """Clamp to [1, 50]: below 1 the depth panel collapses, above 50 it fills the page."""
        return validate_finite_clamped("slice_stretch", proposal["value"], 1.0, 50.0)

    @traitlets.validate("slice_index", "row_index", "col_index")
    def _validate_cut_index(self, proposal: dict) -> int:
        """Clamp a cut index into its axis of ``volume_shape``, so a cut never leaves the volume."""
        size = self.volume_shape[("slice_index", "row_index", "col_index").index(proposal["trait"].name)]
        return max(0, min(int(proposal["value"]), max(0, int(size) - 1)))

    def __init__(
        self,
        data,
        *,
        title: str = "",
        panel_titles: Sequence[str] | None = None,
        page_labels: Sequence[str | None] | None = None,
        show_title: bool = True,
        cmap: str = "plasma",
        sampling: float | Sequence[float] | None = None,
        units: str | Sequence[str] | None = None,
        show_scale_bar: bool = True,
        slice_stretch: float = 10.0,
        view: str = "tilted",
        volume_opacity: float = 0.6,
        slice_plane_opacity: float = 0.25,
        orthographic: bool = False,
        panel_width_px: int = 0,
        show_fft: bool = False,
        fft_window: bool = False,
        smooth: bool = False,
        auto_contrast: bool = True,
        vmin: float | None = None,
        vmax: float | None = None,
        image_vmin_pct: float = 0.0,
        image_vmax_pct: float = 100.0,
        slice_alignment: str = "off",
        dim_labels: Sequence[str] | None = None,
        offline: bool = False,
    ):
        """Flatten the volume to ``(panel, slices, rows, cols)`` float32 and send it with the display traits in one sync."""
        super().__init__()
        # free() and the export clone read these before any volume is stored
        self._data: np.ndarray | None = None
        self._slice_alignment_estimates: dict[int, dict] = {}
        self._syncing_plane_visibility = False
        self._syncing_pages = False
        volume, title, panel_titles, n_pages, panels_per_page, page_labels, voxel_size_A = self._ingest_volume(
            data, title=title, panel_titles=panel_titles, page_labels=page_labels, sampling=sampling, units=units,
        )
        self._data = volume
        with self.hold_sync():
            self.panel_count = volume.shape[0]
            self.volume_shape = list(volume.shape[1:])
            self.n_pages = n_pages
            self.panels_per_page = panels_per_page
            self.page_labels = page_labels
            self.panel_titles = panel_titles
            self.slice_index, self.row_index, self.col_index = (size // 2 for size in self.volume_shape)
            self.title = title
            self.show_title = bool(show_title)
            self.cmap = cmap
            self.voxel_size_A = voxel_size_A
            self.show_scale_bar = bool(show_scale_bar)
            self.slice_stretch = float(slice_stretch)
            self.view = view
            self.volume_opacity = float(volume_opacity)
            self.slice_plane_opacity = float(slice_plane_opacity)
            self.orthographic = bool(orthographic)
            self.panel_width_px = int(panel_width_px)
            self.show_fft = bool(show_fft)
            self.fft_window = bool(fft_window)
            self.smooth = bool(smooth)
            self.auto_contrast = bool(auto_contrast)
            self.vmin = vmin
            self.vmax = vmax
            self.image_vmin_pct = float(image_vmin_pct)
            self.image_vmax_pct = float(image_vmax_pct)
            self.slice_alignment = slice_alignment
            self.slice_alignment_cached = self.slice_alignment != "off"
            if dim_labels is not None:
                self.dim_labels = list(dim_labels)
            self.offline = bool(offline)
            if self.offline:
                # uint8 against the global range: the browser rescales with _offline_min/_max
                print(f"Show3DSlices packs the {'x'.join(map(str, volume.shape[1:]))} volume as uint8 over its range "
                      "(256 levels); offline=False, or export_html(encoding='full'), keeps every value exact.")
                low, high = float(volume.min()), float(volume.max())
                self._offline_min, self._offline_max = low, high
                packed = np.zeros(volume.shape, dtype=np.uint8)
                if high > low:
                    # one slice at a time: the float32 working copy stays one slice, not one volume
                    for panel, slab in np.ndindex(volume.shape[:2]):
                        packed[panel, slab] = np.clip(np.rint((volume[panel, slab].astype(np.float32) - low) * (255.0 / (high - low))), 0, 255)
                self.volume_dtype = "uint8"
                self.volume_bytes = memoryview(packed).cast("B")
            else:
                self.volume_dtype = volume.dtype.name
                self.volume_bytes = memoryview(volume).cast("B")
        if self.slice_alignment == "auto":
            # each page leans its own way: every panel is fitted now, so each page opens with its own fit
            for panel in range(int(self.panel_count)):
                self.estimate_slice_alignment(panel=panel, apply=panel == int(self.active_panel))
        self._register_common_observers()
        self.observe(self._on_show_slice_planes_change, names=["show_slice_planes"])
        self.observe(self._on_plane_visibility_change, names=["plane_visibility"])
        self.observe(self._on_slice_alignment_request_change, names=["_slice_alignment_request"])

    def __repr__(self) -> str:
        """Pages, panels, volume shape, active page and panel, cut indices and colormap on one line."""
        pages = f"{self.n_pages} pages × " if int(self.n_pages) > 1 else ""
        panels = f"{self.panels_per_page or self.panel_count} panels × " if int(self.panels_per_page or self.panel_count) > 1 else ""
        return (
            f"Show3DSlices({pages}{panels}{'×'.join(map(str, self.volume_shape))}, page={self.page_idx}, "
            f"active_panel={self.active_panel}, slices=({self.slice_index},{self.row_index},{self.col_index}), cmap={self.cmap})"
        )

    # --- slice alignment ----------------------------------------------------------

    def estimate_slice_alignment(self, *, panel: int | None = None, apply: bool = True, force: bool = False) -> dict:
        """Fit one global row/col display shift per slice for a panel.

        See ``alignment.estimate_global_slice_alignment`` for the method. The
        estimate is cached per panel so the Align toggle in the browser does not
        re-register the stack on every raw/aligned switch; ``force`` recomputes.
        The panel's slopes are kept in ``panel_shifts_px_per_slice``, which the
        browser shows when the panel's page is open in ``"auto"``. With ``apply``
        they are also written to ``row_shift_px_per_slice`` /
        ``col_shift_px_per_slice`` and ``slice_alignment`` becomes ``"auto"``.
        """
        if self._data is None:
            raise ValueError("Cannot estimate slice alignment after free(); rebuild the widget first.")
        panel_idx = max(0, min(int(self.active_panel if panel is None else panel), int(self.panel_count) - 1))
        cached = panel_idx in self._slice_alignment_estimates and not force
        if not cached:
            result = estimate_global_slice_alignment(self._data[panel_idx])
            result["panel"] = panel_idx
            self._slice_alignment_estimates[panel_idx] = result
        result = copy.deepcopy(self._slice_alignment_estimates[panel_idx])
        fits = list(self.panel_shifts_px_per_slice) + [{}] * (int(self.panel_count) - len(self.panel_shifts_px_per_slice))
        fits[panel_idx] = {"row": result["row_shift_px_per_slice"], "col": result["col_shift_px_per_slice"]}
        self.panel_shifts_px_per_slice = fits
        if apply:
            row, col = result["row_shift_px_per_slice"], result["col_shift_px_per_slice"]
            with self.hold_sync():
                self.row_shift_px_per_slice = row
                self.col_shift_px_per_slice = col
                self.slice_alignment = "auto"
                self.slice_alignment_cached = True
                self.slice_alignment_status = f"{'Cached' if cached else 'Aligned'} row {row:+.3f} px/slice, col {col:+.3f} px/slice"
        return result

    def reset_slice_alignment(self) -> Self:
        """Turn off post-alignment and discard the cached estimates."""
        self._slice_alignment_estimates.clear()
        with self.hold_sync():
            self.slice_alignment = "off"
            self.row_shift_px_per_slice = 0.0
            self.col_shift_px_per_slice = 0.0
            self.slice_alignment_cached = False
            self.panel_shifts_px_per_slice = []
            self.slice_alignment_status = ""
        return self

    def _on_slice_alignment_request_change(self, change: dict) -> None:
        """Serve the browser's Align button: estimate for a panel, or reset."""
        raw = str(change.get("new") or "")
        if not raw:
            return
        try:
            payload = json.loads(raw)
            mode = str(payload.get("mode", "estimate")).lower()
            if mode == "reset":
                self.reset_slice_alignment()
            elif mode == "estimate":
                self.slice_alignment_status = "Estimating slice alignment..."
                self.estimate_slice_alignment(panel=payload.get("panel"), force=bool(payload.get("force", False)))
            elif mode != "clear":
                raise ValueError(f"unknown slice-alignment request mode {mode!r}")
        except (ValueError, TypeError, KeyError) as exc:
            # the toolbar shows the failure; raising would only reach the kernel log
            self.slice_alignment_status = f"Slice alignment failed: {exc}"
        finally:
            self._slice_alignment_request = ""

    def _stop_playback_on_free(self) -> None:
        self.playing = False
        self._slice_alignment_estimates.clear()
        self.slice_alignment_cached = False

    def _on_plane_visibility_change(self, change: dict) -> None:
        """The 3D view's master toggle mirrors "any plane visible"."""
        if self._syncing_plane_visibility:
            return
        visible = any(bool(plane) for plane in change["new"])
        if self.show_slice_planes == visible:
            return
        self._syncing_plane_visibility = True
        self.show_slice_planes = visible
        self._syncing_plane_visibility = False

    def _on_show_slice_planes_change(self, change: dict) -> None:
        """Turning the master toggle on restores both planes; off hides both."""
        if self._syncing_plane_visibility:
            return
        visible = bool(change["new"])
        if visible and any(bool(plane) for plane in self.plane_visibility):
            return
        self._syncing_plane_visibility = True
        self.plane_visibility = [visible, visible]
        self._syncing_plane_visibility = False

    def _clone_kwargs(self, *, quantized: bool) -> dict:
        return {"sampling": list(self.voxel_size_A), "units": "A"}
