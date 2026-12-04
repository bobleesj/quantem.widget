"""Widget state plumbing shared by every display widget.

Small mixins, each owning one copy of behaviour that used to be pasted
into each widget class:

``LiveMountMixin``
    Marks the first display handshake so saved-state trimming can tell a live
    mount apart from a notebook save.
``StateFileMixin``
    ``save`` writes the versioned JSON envelope around ``state_dict``.
``SavedStateMixin``
    Adds the ``get_state`` trim that keeps heavy pixel buffers out of the
    saved notebook (widgets with a static preview).

``announce_browser_limit`` says when a display payload is too large to reach
the browser in one message.
"""

import copy
import pathlib

import traitlets

from quantem.widget.utils.display_filter import DISPLAY_FILTER_MODES
from quantem.widget.utils.state_io import read_state, save_state_file
from quantem.widget.utils.ui import PANEL_WIDTHS

# One kernel message above this never reaches the browser: the websocket drops
# and the widget keeps only its static preview. Measured 2026-10-07 with Show3D
# in JupyterLab and Chrome: a 1920 MB stack arrives, a 2176 MB stack does not.
BROWSER_MESSAGE_LIMIT_BYTES = 2 * 1024**3


def announce_browser_limit(widget: str, nbytes: int, display_bin: int = 1) -> None:
    """Print the smallest ``display_bin`` that fits when ``nbytes`` cannot reach the browser.

    The widget does not bin on its own (defaults stay lossless); without this
    line the viewer would silently stay a static picture. ``nbytes`` is the
    payload already binned by ``display_bin``, so the native size is
    ``nbytes * display_bin**2`` and the suggestion is the smallest factor above
    ``display_bin`` whose payload fits: repeating the factor the user already
    passed would not help.
    """
    if nbytes <= BROWSER_MESSAGE_LIMIT_BYTES:
        return
    native = nbytes * display_bin**2
    factor = display_bin + 1
    while native / factor**2 > BROWSER_MESSAGE_LIMIT_BYTES:
        factor += 1
    current = f" with display_bin={display_bin}" if display_bin > 1 else ""
    print(
        f"{widget} display payload is {nbytes / 2**20:.0f} MB{current}; one browser message holds at most "
        f"{BROWSER_MESSAGE_LIMIT_BYTES / 2**20:.0f} MB, so the viewer can only show its static preview. "
        f"Pass display_bin={factor} ({native / factor**2 / 2**20:.0f} MB) for an interactive view."
    )


class LiveMountMixin:
    """Flag the first display handshake.

    ``get_state`` is called both when a notebook is saved and while the live
    frontend mounts. The first live frame must stay
    truthful during the mount, so the display hooks set
    ``_initial_live_mount_state`` for their duration and the trimming in
    ``SavedStateMixin.get_state`` leaves that call alone.
    """

    _initial_live_mount_state = False

    def _with_initial_live_mount_state(self, display_hook, *args, **kwargs):
        """Run one display hook with the live-mount flag set, so its ``get_state`` calls are not trimmed as a save."""
        self._initial_live_mount_state = True
        try:
            return display_hook(*args, **kwargs)
        finally:
            self._initial_live_mount_state = False

    def _repr_mimebundle_(self, **kwargs):
        """The display bundle, built while the live-mount flag is set."""
        return self._with_initial_live_mount_state(super()._repr_mimebundle_, **kwargs)

    def _ipython_display_(self):
        """The notebook display, published while the live-mount flag is set."""
        return self._with_initial_live_mount_state(super()._ipython_display_)


class DisplayTraitsMixin(traitlets.HasTraits):
    """Common synced display chrome traits shared by interactive viewer widgets."""

    title = traitlets.Unicode("").tag(sync=True)
    show_title = traitlets.Bool(True).tag(sync=True)
    show_controls = traitlets.Bool(True).tag(sync=True)
    controls_collapsed = traitlets.Bool(False).tag(sync=True)
    show_scale_bar = traitlets.Bool(True).tag(sync=True)
    _export_light = traitlets.Bool(False).tag(sync=True)


class GalleryTraitsMixin(DisplayTraitsMixin):
    """Synced gallery, paging, ROI, contrast, and browser-filter traits shared by Show2D and Show3D."""

    _FILTER_STATE_KEYS: tuple[str, ...] = (
        "denoise", "denoise_sigma", "denoise_bin", "denoise_scope", "show_denoise",
        "denoise_enabled", "denoise_modes", "denoise_sigmas", "denoise_bins",
        "frequency_filter", "frequency_filter_enabled", "frequency_filter_cutoff",
        "frequency_filter_center", "frequency_filter_width", "frequency_filter_modes",
        "frequency_filter_cutoffs", "frequency_filter_centers", "frequency_filter_widths",
        "frequency_filter_scope", "show_frequency_filter",
    )

    folder_waiting = traitlets.Bool(False).tag(sync=True)
    folder_status = traitlets.Unicode("").tag(sync=True)
    n_pages = traitlets.Int(1).tag(sync=True)
    page_idx = traitlets.Int(0).tag(sync=True)
    panels_per_page = traitlets.Int(0).tag(sync=True)
    page_labels = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
    page_starred = traitlets.List(traitlets.Int(), default_value=[]).tag(sync=True)
    height = traitlets.Int(1).tag(sync=True)
    width = traitlets.Int(1).tag(sync=True)
    display_bin = traitlets.Int(1).tag(sync=True)
    denoise = traitlets.Enum(DISPLAY_FILTER_MODES, default_value="none").tag(sync=True)
    denoise_sigma = traitlets.Float(4.0).tag(sync=True)
    denoise_bin = traitlets.Int(1).tag(sync=True)
    denoise_modes = traitlets.List(traitlets.Enum(DISPLAY_FILTER_MODES), default_value=[]).tag(sync=True)
    denoise_sigmas = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    denoise_bins = traitlets.List(traitlets.Int(), default_value=[]).tag(sync=True)
    denoise_scope = traitlets.Enum(["all", "panel"], default_value="all").tag(sync=True)
    denoise_banner = traitlets.Unicode("").tag(sync=True)
    show_denoise = traitlets.Bool(False).tag(sync=True)
    denoise_enabled = traitlets.Bool(True).tag(sync=True)
    frequency_filter = traitlets.Enum(["none", "lowpass", "highpass", "bandpass"], default_value="none").tag(sync=True)
    frequency_filter_enabled = traitlets.Bool(False).tag(sync=True)
    frequency_filter_cutoff = traitlets.Float(0.15).tag(sync=True)
    frequency_filter_center = traitlets.Float(0.30).tag(sync=True)
    frequency_filter_width = traitlets.Float(0.12).tag(sync=True)
    frequency_filter_modes = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
    frequency_filter_cutoffs = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    frequency_filter_centers = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    frequency_filter_widths = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    frequency_filter_scope = traitlets.Enum(["all", "panel"], default_value="all").tag(sync=True)
    show_frequency_filter = traitlets.Bool(False).tag(sync=True)
    _offline_mins = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    _offline_maxs = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    labels = traitlets.List(traitlets.Unicode()).tag(sync=True)
    panel_title_spans = traitlets.List(default_value=[]).tag(sync=True)
    starred = traitlets.List(traitlets.Int()).tag(sync=True)
    hidden_panels = traitlets.List(traitlets.Int(), default_value=[]).tag(sync=True)
    hidden_page_slots = traitlets.List(traitlets.Int(), default_value=[]).tag(sync=True)
    panel_order = traitlets.List(traitlets.Int(), default_value=[]).tag(sync=True)
    selected_panels = traitlets.List(traitlets.Int(), default_value=[]).tag(sync=True)
    show_panel_titles = traitlets.Bool(True).tag(sync=True)
    panel_gap_px = traitlets.Int(0).tag(sync=True)
    panel_cmaps = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
    log_scale = traitlets.Bool(False).tag(sync=True)
    contrast_preset = traitlets.Unicode("custom").tag(sync=True)
    vmin = traitlets.Float(None, allow_none=True).tag(sync=True)
    vmax = traitlets.Float(None, allow_none=True).tag(sync=True)
    panel_annotations = traitlets.List(traitlets.List(traitlets.Dict()), default_value=[]).tag(sync=True)
    panel_overlays = traitlets.List(traitlets.List(traitlets.Dict()), default_value=[]).tag(sync=True)
    pixel_size = traitlets.Float(0.0).tag(sync=True)
    show_zoom_indicator = traitlets.Bool(False).tag(sync=True)
    panel_width_px = traitlets.Int(PANEL_WIDTHS["medium"]).tag(sync=True)
    smooth = traitlets.Bool(False).tag(sync=True)
    link_contrast = traitlets.Bool(True).tag(sync=True)
    show_fft = traitlets.Bool(False).tag(sync=True)
    fft_window = traitlets.Bool(True).tag(sync=True)
    roi_active = traitlets.Bool(False).tag(sync=True)
    roi_list = traitlets.List([]).tag(sync=True)
    roi_selected_idx = traitlets.Int(-1).tag(sync=True)
    profile_line = traitlets.List(traitlets.Dict()).tag(sync=True)


class StateFileMixin:
    """``state_dict``, ``load_state_dict``, and ``save`` for every widget listing ``_STATE_KEYS``."""

    _STATE_KEYS: tuple[str, ...] = ()
    _STATE_WIDGET_MARKER: bool = False

    def state_dict(self) -> dict:
        """JSON-serializable snapshot of user-tunable traits (no pixel buffers)."""
        state = {"_widget": type(self).__name__} if self._STATE_WIDGET_MARKER else {}
        for key in self._STATE_KEYS:
            value = getattr(self, key)
            state[key] = copy.deepcopy(value) if isinstance(value, (dict, list)) else value
        return state

    def _read_state_dict(self, state: dict | str | pathlib.Path) -> dict:
        """Read, validate, and strip any widget marker from a ``state_dict``, envelope, or ``save`` file."""
        name = type(self).__name__
        keys = ("_widget", *self._STATE_KEYS) if self._STATE_WIDGET_MARKER else self._STATE_KEYS
        parsed = dict(read_state(state, name, keys))
        if self._STATE_WIDGET_MARKER:
            marker = parsed.pop("_widget", None)
            if marker is not None and marker != name:
                raise ValueError(f"load_state_dict: state was saved from {marker!r}, not {name}.")
        return parsed

    def _apply_vmin_vmax(self, state: dict) -> None:
        """Reset and apply cross-validated ``vmin``/``vmax`` pairs from ``state``."""
        if "vmin" in state or "vmax" in state:
            new_vmin = state.pop("vmin", self.vmin)
            new_vmax = state.pop("vmax", self.vmax)
            self.vmin = None
            self.vmax = None
            self.vmin = None if new_vmin is None else float(new_vmin)
            self.vmax = None if new_vmax is None else float(new_vmax)

    def load_state_dict(self, state: dict | str | pathlib.Path) -> None:
        """Restore a ``state_dict``, its envelope, or a ``save`` file; unknown keys raise."""
        for key, value in self._read_state_dict(state).items():
            setattr(self, key, value)

    def save(self, path: str | pathlib.Path) -> None:
        """Write the display state (not the pixels) to a versioned JSON file.

        The envelope records the widget class and its ``schema`` so
        ``load_state_dict`` can refuse a file written by another widget or by
        a release with another layout.
        """
        save_state_file(path, type(self).__name__, self.state_dict())


class SavedStateMixin(StateFileMixin, LiveMountMixin):
    """Saved-notebook trim of ``get_state`` for widgets with a static preview.

    Widgets list the synced traits that hold pixels in ``_UNSAVED_HEAVY_KEYS``
    and mix in ``StaticFallbackMixin`` for the preview image.
    """

    _UNSAVED_HEAVY_KEYS: tuple[str, ...] = ()
    _save_state = False

    def get_state(self, key=None, drop_defaults=False):
        """Trait state for comm sync and notebook embedding.

        ipywidgets calls this with ``key=None`` to snapshot the FULL state that
        gets written into the saved notebook's ``metadata.widgets``. When
        ``save_state`` is False the heavy pixel buffers are dropped from that
        snapshot, so a plain widget does not bake hundreds of MB into the
        .ipynb, and the static preview is filled in so a kernel-less reopen
        still shows the image. Targeted syncs (``key`` is a name or set, used
        by hold_sync / send_state during live rendering) are untouched, so the
        frontend still receives every buffer. ``save_state=True`` embeds
        everything so a reopened notebook restores the interactive widget
        without a kernel.
        """
        state = super().get_state(key=key, drop_defaults=drop_defaults)
        if key is None and not self._save_state and not self._initial_live_mount_state:
            if not self._static_fallback_enabled():
                state.pop("_static_fallback_image", None)
                state.pop("_static_fallback_mime", None)
            elif not self._static_fallback_image:
                png = self._static_fallback_png_b64()
                if png:
                    self._store_static_fallback_preview(png)
                    state["_static_fallback_image"] = self._static_fallback_image
                    state["_static_fallback_mime"] = self._static_fallback_mime
            for heavy_key in self._UNSAVED_HEAVY_KEYS:
                state.pop(heavy_key, None)
        return state
