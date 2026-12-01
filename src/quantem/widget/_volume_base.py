"""Shared volume ingestion, traits, validators, paging, state, and HTML export for Show3DSlices & Show3DVolume."""

import copy
import gc
import math
import pathlib
from collections.abc import Sequence
from typing import Self

import anywidget
import numpy as np
import traitlets

from quantem.widget.adapters import core as core_adapter
from quantem.widget.colormap import validate_cmap
from quantem.widget.export import HtmlExportMixin, export_slug
from quantem.widget.pages import resolve_page_labels
from quantem.widget.state import StateFileMixin
from quantem.widget.units import axis_step, image_axes, per_axis, stated
from quantem.widget.utils.array import to_numpy
from quantem.widget.utils.state_io import read_state
from quantem.widget.utils.ui import validate_display_limits

# Sample types the browser and the GPU hold as they are, every value exact; any other type becomes float32.
_NATIVE_DTYPES = frozenset({"uint8", "int8", "uint16", "int16", "float32"})
_VIEWS = frozenset({"tilted", "top", "side"})


def _voxel_size_A(sampling: float | Sequence[float], units: str | Sequence[str]) -> list[float]:
    """Voxel sampling as ``[slice, row, col]`` in Angstrom; an axis in frames or pixels gets 0 (no scale bar)."""
    samples = per_axis(sampling, 3)
    if len(samples) != 3:
        raise ValueError(f"sampling must be a scalar or 3 values (slice, row, col), got {len(samples)}")
    unit_list = per_axis(units, 3)
    if any(not math.isfinite(float(sample)) or float(sample) < 0 for sample in samples):
        raise ValueError(f"sampling must be finite and >= 0, got {samples}")
    axes = []
    for sample, unit in zip(samples, unit_list):
        step = axis_step(sample, unit)
        if step is not None and step[0] != "length":
            raise ValueError(
                f"Scale bar draws in a length; axis unit {unit!r} is a {step[0]}. "
                "Use 'angstrom', 'nm' or 'pm', or 'frame' / 'pixels' for an axis without a length."
            )
        axes.append(0.0 if step is None else step[1])
    return axes


def _flatten_pages(
    data: np.ndarray,
    panel_titles: Sequence[str] | None,
    page_labels: Sequence[str | None] | None,
) -> tuple[np.ndarray, list[str], int, int, list[str]]:
    """Flatten pages into one ``(panel, slices, rows, cols)`` stack."""
    if data.ndim == 3:
        data = data[None]
    if data.ndim == 4 and page_labels is not None:
        data = data[:, None]
    if data.ndim == 5:
        n_pages, panels_per_page = int(data.shape[0]), int(data.shape[1])
        labels = resolve_page_labels(page_labels, [f"Page {idx + 1}" for idx in range(n_pages)], n_pages)
        if panel_titles is None:
            slot_titles = ["Volume" if panels_per_page == 1 else f"Panel {idx + 1}" for idx in range(panels_per_page)]
            titles = slot_titles * n_pages
        elif len(panel_titles) == panels_per_page:
            titles = [str(value) for _ in range(n_pages) for value in panel_titles]
        elif len(panel_titles) == n_pages * panels_per_page:
            titles = [str(value) for value in panel_titles]
        else:
            raise ValueError(
                f"panel_titles for paged volumes must have length {panels_per_page} "
                f"or {n_pages * panels_per_page}, got {len(panel_titles)}"
            )
        return data.reshape(n_pages * panels_per_page, *data.shape[2:]), titles, n_pages, panels_per_page, labels
    if data.ndim != 4:
        raise ValueError(f"Expected 3D or 4D panel volume data, got {data.ndim}D")
    n_panels = int(data.shape[0])
    if panel_titles is None:
        titles = [] if n_panels == 1 else [f"Panel {idx + 1}" for idx in range(n_panels)]
    else:
        titles = [str(value) for value in panel_titles]
        if len(titles) != n_panels:
            raise ValueError(f"panel_titles length {len(titles)} must match panel_count {n_panels}")
    return data, titles, 1, 0, []


def _all_finite(volume: np.ndarray) -> bool:
    """True when every value is finite, checked one slice at a time."""
    flat = volume.reshape(-1, *volume.shape[-2:])
    return all(bool(np.isfinite(flat[index]).all()) for index in range(flat.shape[0]))


def validate_choice(name: str, allowed: frozenset[str] | set[str], value, default: str | None = None) -> str:
    """Normalize string choice ``value`` (stripping and lowercasing) and raise ``TraitError`` if not in ``allowed``."""
    raw = default if (not value and default is not None) else value
    normalized = str(raw).strip().lower()
    if normalized not in allowed:
        raise traitlets.TraitError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return normalized


def validate_finite_clamped(name: str, value, low: float, high: float) -> float:
    """Ensure float trait ``value`` is finite and clamp to ``[low, high]``."""
    num = float(value)
    if not math.isfinite(num):
        raise traitlets.TraitError(f"{name} must be finite, got {value}")
    return max(low, min(high, num))


class _VolumeWidgetBase(StateFileMixin, HtmlExportMixin, anywidget.AnyWidget):
    """Shared base for 3D volume viewers (``Show3DSlices`` and ``Show3DVolume``)."""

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
    voxel_size_A = traitlets.List(traitlets.Float(), default_value=[0.0, 0.0, 0.0]).tag(sync=True)
    show_scale_bar = traitlets.Bool(True).tag(sync=True)
    slice_stretch = traitlets.Float(10.0).tag(sync=True)
    view = traitlets.Unicode("tilted").tag(sync=True)
    panel_width_px = traitlets.Int(0).tag(sync=True)
    view_state = traitlets.Dict(default_value={}).tag(sync=True)
    show_controls = traitlets.Bool(True).tag(sync=True)
    controls_collapsed = traitlets.Bool(False).tag(sync=True)
    orthographic = traitlets.Bool(False).tag(sync=True)
    show_colorbar = traitlets.Bool(False).tag(sync=True)
    volume_opacity = traitlets.Float(0.6).tag(sync=True)
    dim_labels = traitlets.List(traitlets.Unicode(), default_value=["slice", "row", "col"]).tag(sync=True)

    _HTML_ENCODINGS = ("full", "uint8")

    _validate_cmap = traitlets.validate("cmap")(validate_cmap)
    _validate_vmin_vmax = traitlets.validate("vmin", "vmax")(validate_display_limits)

    @traitlets.validate("view")
    def _validate_view(self, proposal: dict) -> str:
        value = proposal["value"]
        if value not in _VIEWS:
            raise traitlets.TraitError(f'view must be "tilted", "top" or "side", got {value!r}')
        return value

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
            raise traitlets.TraitError(
                f"panel_titles must be empty or length panel_count={self.panel_count}, got {len(value)}"
            )
        return value

    @traitlets.validate("page_labels")
    def _validate_page_labels(self, proposal: dict) -> list[str]:
        value = [str(label) for label in proposal["value"]]
        if len(value) not in (0, int(self.n_pages)):
            raise traitlets.TraitError(
                f"page_labels must be empty or length n_pages={self.n_pages}, got {len(value)}"
            )
        return value

    @traitlets.validate("dim_labels")
    def _validate_dim_labels(self, proposal: dict) -> list[str]:
        raw = proposal["value"]
        if isinstance(raw, (str, bytes)) or len(raw) != 3 or not all(isinstance(label, str) for label in raw):
            raise traitlets.TraitError(f"dim_labels must be a list of 3 strings, got {raw!r}")
        return list(raw)

    def _ingest_volume(
        self,
        data,
        *,
        title: str,
        panel_titles: Sequence[str] | None,
        page_labels: Sequence[str | None] | None,
        sampling: float | Sequence[float] | None,
        units: str | Sequence[str] | None,
        validate_recorded_units: bool = False,
    ) -> tuple[np.ndarray, str, list[str], int, int, list[str], list[float]]:
        """Validate/normalize volume input and sampling into contiguous ``(panel, slices, rows, cols)``."""
        is_dataset = core_adapter.is_dataset(data, ndim=3)
        recorded = _voxel_size_A(list(data.sampling)[-3:], list(data.units)[-3:]) if is_dataset else [0.0, 0.0, 0.0]
        if sampling is None and not any(recorded):
            image_axes(None, units)
        elif validate_recorded_units and sampling is None and units is not None:
            _voxel_size_A([1.0, 1.0, 1.0], units)
        voxel_size_A = [0.0, 0.0, 0.0] if sampling is None else _voxel_size_A(sampling, "angstrom" if units is None else units)
        if is_dataset:
            title = title or data.name
            voxel_size_A = [
                step or 0.0
                for step in stated("sampling", [step or None for step in voxel_size_A], [step or None for step in recorded])
            ]
            data = core_adapter.as_array(data)
        data = to_numpy(data)
        if 0 in data.shape:
            raise ValueError(f"Empty volume: shape {data.shape}. All dims must be >= 1.")
        if np.iscomplexobj(data):
            raise TypeError(f"{type(self).__name__} does not accept complex data. Pass np.abs(arr) or np.angle(arr).")
        data, titles, n_pages, panels_per_page, labels = _flatten_pages(data, panel_titles, page_labels)
        if data.dtype.name in _NATIVE_DTYPES and data.dtype.isnative:
            volume = np.ascontiguousarray(data)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                volume = np.ascontiguousarray(data, dtype=np.float32)
        if volume.dtype.kind == "f" and not _all_finite(volume):
            raise ValueError("Data contains NaN, inf, or values beyond float32 range. Clean with np.nan_to_num first.")
        return volume, str(title), titles, n_pages, panels_per_page, labels, voxel_size_A

    def _register_common_observers(self) -> None:
        self.observe(self._on_page_change, names=["page_idx"])
        self.observe(self._on_active_panel_change, names=["active_panel"])
        self.observe(self._on_export_request_change, names=["export_request"])

    def state_dict(self) -> dict:
        """JSON-serializable snapshot of every user-tunable trait (no voxels)."""
        state = {"_widget": type(self).__name__}
        for key in self._STATE_KEYS:
            value = getattr(self, key)
            state[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
        return state

    def load_state_dict(self, state: dict | str | pathlib.Path) -> None:
        """Apply a ``state_dict`` snapshot, envelope, or ``save`` file onto this widget."""
        name = type(self).__name__
        parsed = dict(read_state(state, name, ("_widget", *self._STATE_KEYS)))
        marker = parsed.pop("_widget", None)
        if marker is not None and marker != name:
            raise ValueError(f"load_state_dict: state was saved from {marker!r}, not {name}.")
        if "page_labels" in parsed and len(parsed["page_labels"]) != int(self.n_pages):
            parsed.pop("page_labels")
        for key in ("panel_titles", "panel_shifts_px_per_slice"):
            if key in parsed and len(parsed[key]) not in (0, int(self.panel_count)):
                parsed.pop(key)
        if "vmin" in parsed or "vmax" in parsed:
            new_vmin = parsed.pop("vmin", self.vmin)
            new_vmax = parsed.pop("vmax", self.vmax)
            self.vmin = None
            self.vmax = None
            self.vmin = None if new_vmin is None else float(new_vmin)
            self.vmax = None if new_vmax is None else float(new_vmax)
        for key, value in parsed.items():
            setattr(self, key, value)

    def _stop_playback_on_free(self) -> None:
        return None

    def free(self) -> None:
        """Release the volume and its synced bytes. Idempotent."""
        if self._data is None:
            return
        self._stop_playback_on_free()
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

    def export_html(self, path: str | pathlib.Path | None = None, *, title: str | None = None, encoding: str = "full") -> pathlib.Path:
        """Write a standalone HTML viewer that opens with no kernel and no network."""
        if self._data is None:
            raise ValueError("Cannot export HTML after free(); rebuild the widget first.")
        return self._write_export_and_report(path, title=title, **self._html_export_choice(encoding, None))

    def _default_html_export_path(self, quantized: bool) -> pathlib.Path:
        slug = export_slug(self.title, type(self).__name__.lower())
        mode = "quantized" if quantized else "exact"
        return pathlib.Path.cwd() / f"{slug}_{'x'.join(map(str, self.volume_shape))}_{mode}.html"

    def _export_clone_data(self) -> np.ndarray:
        if int(self.n_pages) > 1:
            return self._data.reshape(int(self.n_pages), int(self.panels_per_page), *self.volume_shape)
        return self._data

    def _clone_kwargs(self, *, quantized: bool) -> dict:
        return {}

    def _clone_for_html_export(self, *, quantized: bool) -> Self:
        clone = type(self)(
            self._export_clone_data(),
            title=self.title,
            panel_titles=list(self.panel_titles) or None,
            page_labels=list(self.page_labels) if int(self.n_pages) > 1 else None,
            dim_labels=list(self.dim_labels),
            offline=quantized,
            **self._clone_kwargs(quantized=quantized),
        )
        clone.load_state_dict(self.state_dict())
        clone.export_enabled = False
        clone._export_light = True
        return clone

    def _release_export_clone(self, clone) -> None:
        clone.free()
        clone.close()
