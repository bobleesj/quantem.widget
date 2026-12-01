"""Show3DVolume: interactive WebGPU 3D volume rendering studio.

Reuses the exact input shapes and unit conventions of ``Show3DSlices``
(``(slices, rows, cols)``, ``(panel, slices, rows, cols)``,
``(page, panel, slices, rows, cols)``, or ``(page, slices, rows, cols)``
with ``page_labels``) with camera-locked multi-panel comparison, transfer
function controls, 3D clip box, turntable orbit, 3D point markers, and
auto atom/peak detection.
"""

import copy
import gc
import math
import numbers
import pathlib
from collections.abc import Sequence
from typing import Any, Self

import anywidget
import numpy as np
import traitlets

from quantem.widget.adapters import core as core_adapter
from quantem.widget.colormap import VALID_CMAPS
from quantem.widget.export import HtmlExportMixin, export_slug
from quantem.widget.show3dslices.widget import (
    _NATIVE_DTYPES,
    _all_finite,
    _flatten_pages,
    _voxel_size_A,
)
from quantem.widget.state import StateFileMixin
from quantem.widget.units import image_axes, stated
from quantem.widget.utils.array import to_numpy
from quantem.widget.utils.state_io import read_state
from quantem.widget.utils.ui import PANEL_WIDTHS, resolve_panel_width, validate_display_limits

_RENDER_MODES = frozenset({"alpha", "mip", "isosurface"})
_VIEWS = frozenset({"tilted", "top", "side"})
_ANIMATION_PRESETS = frozenset({"orbit", "rock", "slice_sweep", "cutaway", "iso_sculpt", "showcase"})
_DIFF_MODES = frozenset({"signed", "abs"})
_DIFF_ALIGNS = frozenset({"raw", "zero-mean", "gain-offset"})
_DIFF_CMAPS = VALID_CMAPS | {"icefire"}


def _normalize_clip_bounds(values: Sequence[object]) -> list[float]:
    """Validate a normalized ``[min, max]`` range inside ``[0, 1]``."""
    raw = list(values)
    if len(raw) != 2:
        raise traitlets.TraitError(f"Clip range must have 2 elements [min, max], got {len(raw)}")
    lo = float(raw[0])
    hi = float(raw[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise traitlets.TraitError(f"Clip range bounds must be finite, got {raw!r}")
    lo = max(0.0, min(1.0, lo))
    hi = max(0.0, min(1.0, hi))
    if lo > hi:
        lo, hi = hi, lo
    return [lo, hi]


def _normalize_markers(markers: Any) -> list[dict[str, Any]]:
    """Normalize 3D point markers to finite ``[{"slice", "row", "col", ...}]`` dicts."""
    if markers is None:
        return []
    if hasattr(markers, "positions_native"):
        markers = markers.positions_native

    # Handle numpy/torch/array-like (N, 3) or single sequence of tuples
    if hasattr(markers, "__array__") or (
        isinstance(markers, (list, tuple))
        and len(markers) > 0
        and not isinstance(markers[0], dict)
    ):
        arr = np.asarray(to_numpy(markers), dtype=np.float64)
        if arr.size == 0:
            return []
        if arr.ndim == 1:
            if arr.shape[0] != 3:
                raise ValueError(f"A 1D marker vector must have 3 coordinates (slice, row, col), got shape {arr.shape}")
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"Array markers must have shape (N, 3) for (slice, row, col), got {arr.shape}")
        if not np.all(np.isfinite(arr[:, :3])):
            raise ValueError("All 3D marker coordinates must be finite")
        out: list[dict[str, Any]] = []
        for idx in range(arr.shape[0]):
            entry: dict[str, Any] = {
                "slice": float(arr[idx, 0]),
                "row": float(arr[idx, 1]),
                "col": float(arr[idx, 2]),
                "source": "user",
            }
            if arr.shape[1] >= 4 and np.isfinite(arr[idx, 3]):
                entry["intensity"] = float(arr[idx, 3])
            out.append(entry)
        return out

    if not isinstance(markers, Sequence) or isinstance(markers, (str, bytes)):
        raise TypeError(f"markers must be None, array-like (N, 3), or a sequence of dicts, got {type(markers).__name__}")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(markers):
        if not isinstance(item, dict):
            raise TypeError(f"Marker entry at index {idx} must be a dict or coordinate sequence, got {type(item).__name__}")
        raw_s = item.get("slice", item.get("z"))
        raw_r = item.get("row", item.get("y"))
        raw_c = item.get("col", item.get("x"))
        if raw_s is None or raw_r is None or raw_c is None:
            raise ValueError(f"Marker dict at index {idx} must define slice/row/col (or z/y/x)")
        s_val, r_val, c_val = float(raw_s), float(raw_r), float(raw_c)
        if not (math.isfinite(s_val) and math.isfinite(r_val) and math.isfinite(c_val)):
            raise ValueError(f"Marker coordinates at index {idx} must be finite")
        clean: dict[str, Any] = {"slice": s_val, "row": r_val, "col": c_val}
        if "label" in item and item["label"] is not None:
            clean["label"] = str(item["label"])
        if "color" in item and item["color"] is not None:
            clean["color"] = str(item["color"])
        if "panel" in item and item["panel"] is not None:
            clean["panel"] = int(item["panel"])
        if "radius" in item and item["radius"] is not None:
            rad = float(item["radius"])
            if not math.isfinite(rad) or rad <= 0:
                raise ValueError(f"Marker radius at index {idx} must be > 0, got {rad}")
            clean["radius"] = rad
        if "intensity" in item and item["intensity"] is not None:
            inten = float(item["intensity"])
            if math.isfinite(inten):
                clean["intensity"] = inten
        if "species" in item and item["species"] is not None:
            clean["species"] = int(item["species"])
        clean["source"] = str(item.get("source") or "user")
        normalized.append(clean)
    return normalized


def _parse_sigma3(sigma: Any) -> tuple[float, float, float]:
    """Normalize scalar or 3-axis Gaussian sigma into ``(z, row, col)`` voxel sigmas."""
    if isinstance(sigma, (tuple, list, np.ndarray)):
        vals = [float(v) for v in sigma]
        if len(vals) != 3:
            raise ValueError(f"Expected 3-element sigma (z, row, col), got {vals!r}")
        return (vals[0], vals[1], vals[2])
    s = float(sigma)
    return (s, s, s)


def _detect_peaks_numpy(
    volume: np.ndarray,
    blur_sigmas: tuple[Any, Any] | float = (1.0, 2.0),
    threshold_fraction: float = 0.995,
    min_distance: float = 0.0,
    max_peaks: int | None = 500,
    voxel_size_A: Sequence[float] | None = None,
    suppress_z_min: bool = False,
    suppress_z_max: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy/SciPy 3D DoG peak detector with optional anisotropic sigmas & Å NMS."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    vol = np.asarray(volume, dtype=np.float32)
    if isinstance(blur_sigmas, (tuple, list)) and len(blur_sigmas) == 2:
        s_lo = _parse_sigma3(blur_sigmas[0])
        s_hi = _parse_sigma3(blur_sigmas[1])
        resp = gaussian_filter(vol, sigma=s_lo, mode="nearest") - gaussian_filter(vol, sigma=s_hi, mode="nearest")
    else:
        resp = gaussian_filter(vol, sigma=_parse_sigma3(blur_sigmas), mode="nearest")

    thresh = float(np.quantile(resp, float(threshold_fraction)))
    pooled = maximum_filter(resp, size=3, mode="constant", cval=-np.inf)
    is_peak = (resp == pooled) & (resp > thresh)
    if vol.shape[0] > 3:
        if suppress_z_min:
            is_peak[0, :, :] = False
        if suppress_z_max:
            is_peak[-1, :, :] = False
    if vol.shape[1] > 2:
        is_peak[:, [0, -1], :] = False
    if vol.shape[2] > 2:
        is_peak[:, :, [0, -1]] = False

    idx = np.argwhere(is_peak)
    if idx.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
    f0 = resp[ii, jj, kk]
    offsets = np.zeros((idx.shape[0], 3), dtype=np.float32)
    eps = float(np.finfo(np.float32).eps)

    if vol.shape[0] > 2:
        interior_z = (ii > 0) & (ii < vol.shape[0] - 1)
        s_lo_z = np.clip(ii - 1, 0, vol.shape[0] - 1)
        s_hi_z = np.clip(ii + 1, 0, vol.shape[0] - 1)
        f_lo, f_hi = resp[s_lo_z, jj, kk], resp[s_hi_z, jj, kk]
        denom = f_lo - 2.0 * f0 + f_hi
        shift = np.where(interior_z & (np.abs(denom) > eps), 0.5 * (f_lo - f_hi) / np.where(np.abs(denom) > eps, denom, 1.0), 0.0)
        offsets[:, 0] = np.clip(shift, -0.5, 0.5)
    for axis, (a_idx, size) in enumerate(((jj, vol.shape[1]), (kk, vol.shape[2])), start=1):
        if size <= 2:
            continue
        if axis == 1:
            f_lo, f_hi = resp[ii, a_idx - 1, kk], resp[ii, a_idx + 1, kk]
        else:
            f_lo, f_hi = resp[ii, jj, a_idx - 1], resp[ii, jj, a_idx + 1]
        denom = f_lo - 2.0 * f0 + f_hi
        shift = np.where(np.abs(denom) > eps, 0.5 * (f_lo - f_hi) / np.where(np.abs(denom) > eps, denom, 1.0), 0.0)
        offsets[:, axis] = np.clip(shift, -0.5, 0.5)

    positions = idx.astype(np.float32) + offsets
    intensities = vol[ii, jj, kk].astype(np.float32)
    order = np.argsort(-intensities)
    positions = positions[order]
    intensities = intensities[order]

    # Collapse equal-height 26-connected plateau ties deterministically before NMS / cap.
    if positions.shape[0] > 1:
        idx_ordered = idx[order]
        resp_ordered = f0[order]
        plateau_seen: dict[tuple[int, int, int], float] = {}
        plateau_mask = np.ones(positions.shape[0], dtype=bool)
        for a in range(positions.shape[0]):
            iz, ir, ic = int(idx_ordered[a, 0]), int(idx_ordered[a, 1]), int(idx_ordered[a, 2])
            rv = float(resp_ordered[a])
            is_dup = False
            for dz in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        prev = plateau_seen.get((iz + dz, ir + dr, ic + dc))
                        if prev is not None and abs(prev - rv) <= eps * max(1.0, abs(rv)):
                            is_dup = True
                            break
                    if is_dup:
                        break
                if is_dup:
                    break
            if is_dup:
                plateau_mask[a] = False
            else:
                plateau_seen[(iz, ir, ic)] = rv
        positions = positions[plateau_mask]
        intensities = intensities[plateau_mask]

    if min_distance > 0 and positions.shape[0] > 1:
        from scipy.spatial import cKDTree

        query_coords = positions
        if voxel_size_A is not None:
            v_arr = np.asarray(list(voxel_size_A), dtype=np.float32)
            if v_arr.shape == (3,) and np.all(v_arr > 0):
                query_coords = positions * v_arr[None, :]
        neighbors = cKDTree(query_coords).query_ball_point(query_coords, r=float(min_distance))
        suppressed = np.zeros(positions.shape[0], dtype=bool)
        keep: list[int] = []
        for a in range(positions.shape[0]):
            if suppressed[a]:
                continue
            keep.append(a)
            for b in neighbors[a]:
                if b > a:
                    suppressed[b] = True
        positions = positions[keep]
        intensities = intensities[keep]

    if max_peaks is not None and positions.shape[0] > max_peaks:
        positions = positions[:max_peaks]
        intensities = intensities[:max_peaks]

    return positions, intensities


class Show3DVolume(StateFileMixin, HtmlExportMixin, anywidget.AnyWidget):
    """Interactive WebGPU 3D volume studio for single, multi-panel, and paged volumes.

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
        One label per page.
    show_title : bool
        Show the title row.
    cmap : str
        Colormap for every panel.
    sampling : float or (slice, row, col), optional
        Voxel sampling paired with ``units``.
    units : str or sequence of str, optional
        Length unit of ``sampling`` (``"A"``, ``"nm"``, ``"pm"``).
    view : {"tilted", "top", "side"}
        Opening 3D camera orientation.
    size : {"small", "medium", "large", "xlarge"} or int
        Named panel width preset or explicit panel width in CSS pixels.
    panel_width_px : int
        Explicit panel width in CSS pixels; 0 uses ``size``.
    slice_stretch : float
        Optional multiplier on the physical Z depth axis, 0.02 to 50. Default 1.0
        renders the true physical box aspect ratio from ``sampling``, or gently
        expands uncalibrated very thin slabs when ``sampling`` is omitted.
    markers : array_like, AtomicModel, or sequence of dict, optional
        Optional 3D point markers in voxel coordinates ``(slice, row, col)``.
    dim_labels : sequence of str, optional
        Names of axes 0, 1, 2; default ``["slice", "row", "col"]``.
    offline : bool
        Pack the volume as uint8 against its global range for compact standalone HTML.
    """

    _esm = pathlib.Path(__file__).parent.parent / "static" / "show3dvolume.js"

    volume_shape = traitlets.List(traitlets.Int(), default_value=[1, 1, 1]).tag(sync=True)
    panel_count = traitlets.CInt(1).tag(sync=True)
    active_panel = traitlets.CInt(0).tag(sync=True)
    panel_titles = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
    n_pages = traitlets.CInt(1).tag(sync=True)
    page_idx = traitlets.CInt(0).tag(sync=True)
    panels_per_page = traitlets.CInt(0).tag(sync=True)
    page_labels = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)

    volume_bytes = traitlets.Any(b"").tag(sync=True)
    volume_dtype = traitlets.Unicode("float32").tag(sync=True)
    offline = traitlets.Bool(False).tag(sync=True)
    _export_light = traitlets.Bool(False).tag(sync=True)
    _offline_min = traitlets.Float(0.0).tag(sync=True)
    _offline_max = traitlets.Float(1.0).tag(sync=True)
    _offline_mins = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    _offline_maxs = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)

    title = traitlets.Unicode("").tag(sync=True)
    show_title = traitlets.Bool(True).tag(sync=True)
    cmap = traitlets.Unicode("plasma").tag(sync=True)
    log_scale = traitlets.Bool(False).tag(sync=True)
    flip = traitlets.Bool(False).tag(sync=True)
    auto_contrast = traitlets.Bool(True).tag(sync=True)
    vmin = traitlets.Float(None, allow_none=True).tag(sync=True)
    vmax = traitlets.Float(None, allow_none=True).tag(sync=True)
    image_vmin_pct = traitlets.Float(0.0).tag(sync=True)
    image_vmax_pct = traitlets.Float(100.0).tag(sync=True)

    render_mode = traitlets.Unicode("isosurface").tag(sync=True)
    threshold_floor = traitlets.Float(0.12).tag(sync=True)
    volume_opacity = traitlets.Float(0.85).tag(sync=True)
    gamma = traitlets.Float(1.0).tag(sync=True)
    iso_level = traitlets.Float(0.35).tag(sync=True)
    orthographic = traitlets.Bool(True).tag(sync=True)
    show_colorbar = traitlets.Bool(False).tag(sync=True)
    show_axes = traitlets.Bool(False).tag(sync=True)
    show_clip_box = traitlets.Bool(True).tag(sync=True)
    show_scale_bar = traitlets.Bool(True).tag(sync=True)
    show_controls = traitlets.Bool(True).tag(sync=True)
    controls_collapsed = traitlets.Bool(False).tag(sync=True)
    auto_hide_controls = traitlets.Bool(True).tag(sync=True)

    clip_z = traitlets.List(traitlets.Float(), default_value=[0.0, 1.0]).tag(sync=True)
    clip_row = traitlets.List(traitlets.Float(), default_value=[0.0, 1.0]).tag(sync=True)
    clip_col = traitlets.List(traitlets.Float(), default_value=[0.0, 1.0]).tag(sync=True)

    voxel_size_A = traitlets.List(traitlets.Float(), default_value=[0.0, 0.0, 0.0]).tag(sync=True)
    slice_stretch = traitlets.Float(1.0).tag(sync=True)
    view = traitlets.Unicode("tilted").tag(sync=True)
    size = traitlets.Unicode("medium").tag(sync=True)
    panel_width_px = traitlets.Int(450).tag(sync=True)
    view_state = traitlets.Dict(default_value={}).tag(sync=True)
    turntable = traitlets.Bool(False).tag(sync=True)
    turntable_speed = traitlets.Float(1.0).tag(sync=True)
    animation_preset = traitlets.Unicode("showcase").tag(sync=True)

    markers = traitlets.List(traitlets.Dict(), default_value=[]).tag(sync=True)
    show_markers = traitlets.Bool(False).tag(sync=True)
    marker_size = traitlets.Float(4.5).tag(sync=True)
    dim_labels = traitlets.List(traitlets.Unicode(), default_value=["slice", "row", "col"]).tag(sync=True)

    show_diff = traitlets.Bool(False).tag(sync=True)
    diff_mode = traitlets.Unicode("signed").tag(sync=True)
    diff_align = traitlets.Unicode("raw").tag(sync=True)
    diff_cmap = traitlets.Unicode("RdBu_r").tag(sync=True)
    diff_panels = traitlets.List(traitlets.Int(), default_value=[0, 1]).tag(sync=True)
    diff_floor = traitlets.Float(0.15).tag(sync=True)
    diff_iso_level = traitlets.Float(0.25).tag(sync=True)

    _STATE_KEYS = (
        "title", "show_title", "page_idx", "page_labels", "active_panel", "panel_titles",
        "cmap", "log_scale", "flip", "auto_contrast", "vmin", "vmax", "image_vmin_pct",
        "image_vmax_pct", "render_mode", "threshold_floor", "volume_opacity", "gamma",
        "iso_level", "orthographic", "show_colorbar", "show_axes", "show_clip_box",
        "show_scale_bar", "show_controls", "controls_collapsed", "auto_hide_controls", "clip_z", "clip_row",
        "clip_col", "voxel_size_A", "slice_stretch", "view", "size", "panel_width_px",
        "view_state", "turntable", "turntable_speed", "animation_preset", "markers",
        "show_markers", "marker_size", "dim_labels", "show_diff", "diff_mode",
        "diff_align", "diff_cmap", "diff_panels", "diff_floor", "diff_iso_level",
    )

    @traitlets.validate("cmap")
    def _validate_cmap(self, proposal: dict) -> str:
        value = str(proposal["value"])
        if value not in VALID_CMAPS:
            raise traitlets.TraitError(f"Unknown cmap {value!r}. Valid: {sorted(VALID_CMAPS)}")
        return value

    @traitlets.validate("render_mode")
    def _validate_render_mode(self, proposal: dict) -> str:
        value = str(proposal["value"] or "alpha").strip().lower()
        if value not in _RENDER_MODES:
            raise traitlets.TraitError(f"render_mode must be one of {sorted(_RENDER_MODES)}, got {proposal['value']!r}")
        return value

    @traitlets.validate("view")
    def _validate_view(self, proposal: dict) -> str:
        value = str(proposal["value"] or "tilted").strip().lower()
        if value not in _VIEWS:
            raise traitlets.TraitError(f"view must be one of {sorted(_VIEWS)}, got {proposal['value']!r}")
        return value

    @traitlets.validate("animation_preset")
    def _validate_animation_preset(self, proposal: dict) -> str:
        value = str(proposal["value"] or "showcase").strip().lower()
        if value not in _ANIMATION_PRESETS:
            raise traitlets.TraitError(
                f"animation_preset must be one of {sorted(_ANIMATION_PRESETS)}, got {proposal['value']!r}"
            )
        return value

    @traitlets.validate("slice_stretch")
    def _validate_slice_stretch(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"slice_stretch must be finite, got {value}")
        return max(0.02, min(value, 50.0))

    @traitlets.validate("threshold_floor")
    def _validate_threshold_floor(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"threshold_floor must be finite, got {value}")
        return max(0.0, min(0.99, value))

    @traitlets.validate("volume_opacity")
    def _validate_volume_opacity(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"volume_opacity must be finite, got {value}")
        return max(0.0, min(1.0, value))

    @traitlets.validate("gamma")
    def _validate_gamma(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"gamma must be finite, got {value}")
        return max(0.05, min(5.0, value))

    @traitlets.validate("iso_level")
    def _validate_iso_level(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"iso_level must be finite, got {value}")
        return max(0.01, min(0.99, value))

    @traitlets.validate("clip_z", "clip_row", "clip_col")
    def _validate_clip(self, proposal: dict) -> list[float]:
        return _normalize_clip_bounds(proposal["value"])

    @traitlets.validate("voxel_size_A")
    def _validate_voxel_size_A(self, proposal: dict) -> list[float]:
        value = [float(axis) for axis in proposal["value"]]
        if len(value) != 3 or any(not math.isfinite(axis) or axis < 0 for axis in value):
            raise traitlets.TraitError(f"voxel_size_A must be 3 finite values >= 0, got {value}")
        return value

    @traitlets.validate("active_panel")
    def _validate_active_panel(self, proposal: dict) -> int:
        return max(0, min(int(proposal["value"]), max(0, int(self.panel_count) - 1)))

    @traitlets.validate("page_idx")
    def _validate_page_idx(self, proposal: dict) -> int:
        return max(0, min(int(proposal["value"]), max(0, int(self.n_pages) - 1)))

    @traitlets.validate("panel_titles")
    def _validate_panel_titles(self, proposal: dict) -> list[str]:
        value = [str(title) for title in proposal["value"]]
        if len(value) not in (0, int(self.panel_count)):
            raise traitlets.TraitError(f"panel_titles must be empty or length panel_count={self.panel_count}, got {len(value)}")
        return value

    @traitlets.validate("page_labels")
    def _validate_page_labels(self, proposal: dict) -> list[str]:
        value = [str(label) for label in proposal["value"]]
        if len(value) not in (0, int(self.n_pages)):
            raise traitlets.TraitError(f"page_labels must be empty or length n_pages={self.n_pages}, got {len(value)}")
        return value

    @traitlets.validate("dim_labels")
    def _validate_dim_labels(self, proposal: dict) -> list[str]:
        raw = proposal["value"]
        if isinstance(raw, (str, bytes)) or len(raw) != 3 or not all(isinstance(label, str) for label in raw):
            raise traitlets.TraitError(f"dim_labels must be a list of 3 strings, got {raw!r}")
        return list(raw)

    @traitlets.validate("markers")
    def _validate_markers(self, proposal: dict) -> list[dict[str, Any]]:
        try:
            return _normalize_markers(proposal["value"])
        except (TypeError, ValueError) as exc:
            raise traitlets.TraitError(str(exc)) from exc

    @traitlets.validate("diff_mode")
    def _validate_diff_mode(self, proposal: dict) -> str:
        value = str(proposal["value"] or "signed").strip().lower()
        if value not in _DIFF_MODES:
            raise traitlets.TraitError(f"diff_mode must be one of {sorted(_DIFF_MODES)}, got {proposal['value']!r}")
        return value

    @traitlets.validate("diff_align")
    def _validate_diff_align(self, proposal: dict) -> str:
        value = str(proposal["value"] or "raw").strip().lower()
        if value not in _DIFF_ALIGNS:
            raise traitlets.TraitError(f"diff_align must be one of {sorted(_DIFF_ALIGNS)}, got {proposal['value']!r}")
        return value

    @traitlets.validate("diff_cmap")
    def _validate_diff_cmap(self, proposal: dict) -> str:
        value = str(proposal["value"])
        if value not in _DIFF_CMAPS:
            raise traitlets.TraitError(f"Unknown diff_cmap {value!r}. Valid: {sorted(_DIFF_CMAPS)}")
        return value

    @traitlets.validate("diff_floor")
    def _validate_diff_floor(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"diff_floor must be finite, got {value}")
        return max(0.0, min(0.99, value))

    @traitlets.validate("diff_iso_level")
    def _validate_diff_iso_level(self, proposal: dict) -> float:
        value = float(proposal["value"])
        if not math.isfinite(value):
            raise traitlets.TraitError(f"diff_iso_level must be finite, got {value}")
        return max(0.01, min(0.99, value))

    @traitlets.validate("diff_panels")
    def _validate_diff_panels(self, proposal: dict) -> list[int]:
        raw = list(proposal["value"])
        if len(raw) != 2:
            raise traitlets.TraitError(f"diff_panels must have 2 panel indices [a, b], got {len(raw)}")
        out: list[int] = []
        for idx in raw:
            if isinstance(idx, bool):
                raise traitlets.TraitError(f"diff_panels entries must be ints, got {idx!r}")
            val = int(idx)
            if val < 0:
                raise traitlets.TraitError(f"diff_panels indices must be >= 0, got {val}")
            out.append(val)
        return out

    _validate_vmin_vmax = traitlets.validate("vmin", "vmax")(validate_display_limits)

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
        view: str = "tilted",
        size: str | int = "medium",
        panel_width_px: int = 0,
        slice_stretch: float = 1.0,
        markers: Any = None,
        dim_labels: Sequence[str] | None = None,
        offline: bool = False,
    ):
        super().__init__()
        self._data: np.ndarray | None = None
        self._syncing_pages = False

        if isinstance(size, bool):
            raise TypeError("size must be 'small', 'medium', 'large', 'xlarge', or a positive integer pixel width")
        if isinstance(panel_width_px, bool):
            raise TypeError("panel_width_px must be a non-negative integer pixel width")
        if panel_width_px != 0 and int(panel_width_px) < 120:
            raise ValueError(f"panel_width_px must be 0 or >= 120, got {panel_width_px}")
        if isinstance(size, numbers.Integral):
            size_int = int(size)
            if size_int < 120:
                raise ValueError(f"size pixel width must be >= 120, got {size_int}")
            resolved_width_px = int(panel_width_px) if panel_width_px else size_int
            size_preset = "medium"
            for name, px in PANEL_WIDTHS.items():
                if px == resolved_width_px:
                    size_preset = name
                    break
        else:
            resolved_width_px = resolve_panel_width(size, int(panel_width_px))  # type: ignore[arg-type]
            size_preset = str(size)

        is_dataset = core_adapter.is_dataset(data, ndim=3)
        recorded = _voxel_size_A(list(data.sampling)[-3:], list(data.units)[-3:]) if is_dataset else [0.0, 0.0, 0.0]
        if sampling is None and not any(recorded):
            image_axes(None, units)
        elif sampling is None and units is not None:
            _voxel_size_A([1.0, 1.0, 1.0], units)
        voxel_size_A = [0.0, 0.0, 0.0] if sampling is None else _voxel_size_A(sampling, "angstrom" if units is None else units)
        if is_dataset:
            title = title or data.name
            voxel_size_A = [step or 0.0 for step in stated("sampling", [step or None for step in voxel_size_A], [step or None for step in recorded])]
            data = core_adapter.as_array(data)
        data = to_numpy(data)
        if 0 in data.shape:
            raise ValueError(f"Empty volume: shape {data.shape}. All dims must be >= 1.")
        if np.iscomplexobj(data):
            raise TypeError("Show3DVolume does not accept complex data. Pass np.abs(arr) or np.angle(arr).")
        data, panel_titles, n_pages, panels_per_page, page_labels = _flatten_pages(data, panel_titles, page_labels)
        if data.dtype.name in _NATIVE_DTYPES and data.dtype.isnative:
            volume = np.ascontiguousarray(data)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                volume = np.ascontiguousarray(data, dtype=np.float32)
        if volume.dtype.kind == "f" and not _all_finite(volume):
            raise ValueError("Data contains NaN, inf, or values beyond float32 range. Clean with np.nan_to_num first.")
        self._data = volume
        normalized_markers = _normalize_markers(markers)

        resolved_stretch = float(slice_stretch)
        if resolved_stretch == 1.0 and not any(voxel_size_A):
            n_slices, n_rows, n_cols = int(volume.shape[1]), int(volume.shape[2]), int(volume.shape[3])
            max_lat = max(n_rows, n_cols)
            if max_lat > 0 and (n_slices / max_lat) < 0.25:
                resolved_stretch = min(6.0, round((0.35 * max_lat) / max(1, n_slices), 2))

        with self.hold_sync():
            self.panel_count = volume.shape[0]
            self.volume_shape = list(volume.shape[1:])
            self.n_pages = n_pages
            self.panels_per_page = panels_per_page
            self.page_labels = page_labels
            self.panel_titles = panel_titles
            self.title = str(title)
            self.show_title = bool(show_title)
            self.cmap = cmap
            self.voxel_size_A = voxel_size_A
            self.slice_stretch = resolved_stretch
            self.view = view
            self.size = size_preset
            self.panel_width_px = int(resolved_width_px)
            self.markers = normalized_markers
            self.show_markers = bool(normalized_markers)
            if dim_labels is not None:
                self.dim_labels = list(dim_labels)
            self.offline = bool(offline)
            if self.offline:
                print(
                    f"Show3DVolume packs the {'x'.join(map(str, volume.shape[1:]))} volume as uint8 per panel "
                    "(256 levels); offline=False, or export_html(encoding='full'), keeps every value exact."
                )
                mins = [float(volume[p].min()) for p in range(volume.shape[0])]
                maxs = [float(volume[p].max()) for p in range(volume.shape[0])]
                self._offline_mins = mins
                self._offline_maxs = maxs
                self._offline_min = float(min(mins))
                self._offline_max = float(max(maxs))
                packed = np.zeros(volume.shape, dtype=np.uint8)
                for p in range(volume.shape[0]):
                    low, high = mins[p], maxs[p]
                    if high > low:
                        scale = 255.0 / (high - low)
                        for slab in range(volume.shape[1]):
                            packed[p, slab] = np.clip(
                                np.rint((volume[p, slab].astype(np.float32) - low) * scale),
                                0,
                                255,
                            )
                self.volume_dtype = "uint8"
                self.volume_bytes = memoryview(packed).cast("B")
            else:
                self.volume_dtype = volume.dtype.name
                self.volume_bytes = memoryview(volume).cast("B")

        self.observe(self._on_page_change, names=["page_idx"])
        self.observe(self._on_active_panel_change, names=["active_panel"])
        self.observe(self._on_export_request_change, names=["export_request"])

    def __repr__(self) -> str:
        pages = f"{self.n_pages} pages × " if int(self.n_pages) > 1 else ""
        panels = f"{self.panels_per_page or self.panel_count} panels × " if int(self.panels_per_page or self.panel_count) > 1 else ""
        return (
            f"Show3DVolume({pages}{panels}{'×'.join(map(str, self.volume_shape))}, "
            f"mode={self.render_mode}, view={self.view}, cmap={self.cmap}, markers={len(self.markers)})"
        )

    def detect_atoms(
        self,
        *,
        panel: int | None = None,
        blur_sigmas: tuple[float, float] | float = (1.0, 2.0),
        threshold_fraction: float = 0.995,
        min_distance: float = 0.0,
        max_peaks: int | None = 500,
        apply: bool = True,
    ) -> np.ndarray:
        """Detect 3D atomic peaks in a panel via DoG bandpass filtering and sub-voxel refinement.

        Respects active ``clip_z``/``clip_row``/``clip_col`` ROI bounds, scales Z blur sigma by
        physical ``voxel_size_A`` anisotropy when calibrated (``min_distance`` is in Å when
        calibrated, voxels otherwise), and turns ``show_markers=True`` when ``apply=True``.
        """
        if self._data is None:
            raise ValueError("Cannot detect atoms after free(); rebuild the widget first.")
        panel_idx = max(0, min(int(self.active_panel if panel is None else panel), int(self.panel_count) - 1))
        full_vol = self._data[panel_idx]
        n_s, n_r, n_c = full_vol.shape
        z0 = max(0, min(n_s - 1, int(math.floor(float(self.clip_z[0]) * n_s))))
        z1 = max(z0 + 1, min(n_s, int(math.ceil(float(self.clip_z[1]) * n_s))))
        r0 = max(0, min(n_r - 1, int(math.floor(float(self.clip_row[0]) * n_r))))
        r1 = max(r0 + 1, min(n_r, int(math.ceil(float(self.clip_row[1]) * n_r))))
        c0 = max(0, min(n_c - 1, int(math.floor(float(self.clip_col[0]) * n_c))))
        c1 = max(c0 + 1, min(n_c, int(math.ceil(float(self.clip_col[1]) * n_c))))

        roi_vol = full_vol[z0:z1, r0:r1, c0:c1]
        vol = -roi_vol.astype(np.float32) if self.flip else roi_vol

        vz, vr, vc = (float(x) for x in (self.voxel_size_A or [0.0, 0.0, 0.0]))
        calibrated = vz > 0 and vr > 0 and vc > 0
        anisotropic = calibrated and abs(vz - 0.5 * (vr + vc)) > 1e-4

        effective_sigmas: Any = blur_sigmas
        if calibrated:
            mean_lat = 0.5 * (vr + vc)
            z_ratio = max(0.35, min(3.0, mean_lat / vz))
            if isinstance(blur_sigmas, (tuple, list)) and len(blur_sigmas) == 2:
                s0, s1 = float(blur_sigmas[0]), float(blur_sigmas[1])
                effective_sigmas = ((s0 * z_ratio, s0, s0), (s1 * z_ratio, s1, s1))
            else:
                s = float(blur_sigmas)
                effective_sigmas = (s * z_ratio, s, s)

        used_gpu = False
        if not anisotropic:
            try:
                import torch
                from quantem.tomography.atom_trace import seed_peaks

                pos_t, int_t = seed_peaks(
                    torch.as_tensor(vol, dtype=torch.float32),
                    blur_sigmas=blur_sigmas,
                    threshold_fraction=threshold_fraction,
                    min_distance=min_distance,
                    max_peaks=max_peaks,
                )
                positions = pos_t.detach().cpu().numpy().astype(np.float32)
                if positions.shape[0] > 0:
                    positions[:, 0] += z0
                    positions[:, 1] += r0
                    positions[:, 2] += c0
                    intensities = full_vol[
                        np.clip(np.rint(positions[:, 0]).astype(int), 0, n_s - 1),
                        np.clip(np.rint(positions[:, 1]).astype(int), 0, n_r - 1),
                        np.clip(np.rint(positions[:, 2]).astype(int), 0, n_c - 1),
                    ].astype(np.float32)
                else:
                    intensities = int_t.detach().cpu().numpy().astype(np.float32)
                used_gpu = True
            except Exception as exc:
                print(f"Show3DVolume.detect_atoms: using NumPy/SciPy fallback ({type(exc).__name__}).")

        if not used_gpu:
            positions, raw_ints = _detect_peaks_numpy(
                vol,
                blur_sigmas=effective_sigmas,
                threshold_fraction=threshold_fraction,
                min_distance=min_distance,
                max_peaks=max_peaks,
                voxel_size_A=self.voxel_size_A if calibrated else None,
                suppress_z_min=(z0 > 0),
                suppress_z_max=(z1 < n_s),
            )
            if positions.shape[0] > 0:
                positions = positions.copy()
                positions[:, 0] += z0
                positions[:, 1] += r0
                positions[:, 2] += c0
            intensities = -raw_ints if (self.flip and positions.shape[0] > 0) else raw_ints

        result = np.column_stack([positions, intensities]) if positions.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
        if apply:
            new_markers = [
                {
                    "slice": float(result[i, 0]),
                    "row": float(result[i, 1]),
                    "col": float(result[i, 2]),
                    "intensity": float(result[i, 3]),
                    "panel": panel_idx,
                    "source": "auto",
                }
                for i in range(result.shape[0])
            ]
            # Preserve existing markers on other panels and user markers.
            kept = [m for m in self.markers if m.get("source") != "auto" or (m.get("panel") not in (None, panel_idx))]
            self.markers = kept + new_markers
            if new_markers:
                self.show_markers = True
        return result

    def state_dict(self) -> dict:
        """JSON-serializable snapshot of every user-tunable trait (no voxels)."""
        state = {"_widget": "Show3DVolume"}
        for key in self._STATE_KEYS:
            value = getattr(self, key)
            state[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
        return state

    def load_state_dict(self, state: dict | str | pathlib.Path) -> None:
        """Apply a ``state_dict`` snapshot or saved state file onto this widget."""
        state = dict(read_state(state, "Show3DVolume", ("_widget", *self._STATE_KEYS)))
        marker = state.pop("_widget", None)
        if marker is not None and marker != "Show3DVolume":
            raise ValueError(f"load_state_dict: state was saved from {marker!r}, not Show3DVolume.")
        if "page_labels" in state and len(state["page_labels"]) != int(self.n_pages):
            state.pop("page_labels")
        if "panel_titles" in state and len(state["panel_titles"]) not in (0, int(self.panel_count)):
            state.pop("panel_titles")
        if "vmin" in state or "vmax" in state:
            new_vmin = state.pop("vmin", self.vmin)
            new_vmax = state.pop("vmax", self.vmax)
            self.vmin = None
            self.vmax = None
            self.vmin = None if new_vmin is None else float(new_vmin)
            self.vmax = None if new_vmax is None else float(new_vmax)
        for key, value in state.items():
            setattr(self, key, value)

    def free(self) -> None:
        """Release the volume and its synced bytes. Idempotent."""
        if self._data is None:
            return
        self.turntable = False
        self._data = None
        self.volume_bytes = b""
        gc.collect()

    def _on_page_change(self, change: dict) -> None:
        if self._syncing_pages or int(self.n_pages) <= 1 or int(self.panels_per_page) <= 0:
            return
        per_page = int(self.panels_per_page)
        slot = max(0, min(int(self.active_panel) - int(change["old"]) * per_page, per_page - 1))
        self._syncing_pages = True
        self.active_panel = int(change["new"]) * per_page + slot
        self._syncing_pages = False

    def _on_active_panel_change(self, change: dict) -> None:
        if self._syncing_pages or int(self.n_pages) <= 1 or int(self.panels_per_page) <= 0:
            return
        target_page = int(change["new"]) // int(self.panels_per_page)
        if target_page == int(self.page_idx):
            return
        self._syncing_pages = True
        self.page_idx = target_page
        self._syncing_pages = False

    # --- HTML export ----------------------------------------------------------------

    _HTML_ENCODINGS = ("full", "uint8")

    def export_html(self, path: str | pathlib.Path | None = None, *, title: str | None = None, encoding: str = "full") -> pathlib.Path:
        """Write a standalone HTML viewer that opens with no kernel and no network."""
        if self._data is None:
            raise ValueError("Cannot export HTML after free(); rebuild the widget first.")
        return self._write_export_and_report(path, title=title, **self._html_export_choice(encoding, None))

    def _default_html_export_path(self, quantized: bool) -> pathlib.Path:
        slug = export_slug(self.title, "show3dvolume")
        mode = "quantized" if quantized else "exact"
        return pathlib.Path.cwd() / f"{slug}_{'x'.join(map(str, self.volume_shape))}_{mode}.html"

    def _clone_for_html_export(self, *, quantized: bool) -> Self:
        clone_data = self._data
        if int(self.n_pages) > 1:
            clone_data = self._data.reshape(int(self.n_pages), int(self.panels_per_page), *self.volume_shape)
        clone = type(self)(
            clone_data,
            title=self.title,
            panel_titles=list(self.panel_titles) or None,
            page_labels=list(self.page_labels) if int(self.n_pages) > 1 else None,
            sampling=list(self.voxel_size_A) if any(self.voxel_size_A) else None,
            units="A" if any(self.voxel_size_A) else None,
            slice_stretch=self.slice_stretch,
            dim_labels=list(self.dim_labels),
            offline=quantized,
        )
        clone.load_state_dict(self.state_dict())
        clone.export_enabled = False
        clone._export_light = True
        return clone

    def _release_export_clone(self, clone) -> None:
        clone.free()
        clone.close()
