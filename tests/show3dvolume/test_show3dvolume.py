import math
import pathlib

import numpy as np
import pytest

from quantem.widget import Show3DVolume


def _synthetic_lattice_volume(shape=(12, 24, 24), sigma=1.15):
    rng = np.random.default_rng(7)
    vol = rng.normal(0.05, 0.01, size=shape).astype(np.float32)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    sites = [
        (4.0, 8.0, 8.0, 1.0),
        (4.0, 8.0, 16.0, 0.9),
        (8.0, 16.0, 12.0, 0.8),
    ]
    for sz, sy, sx, amp in sites:
        r2 = (zz - sz) ** 2 + (yy - sy) ** 2 + (xx - sx) ** 2
        vol += amp * np.exp(-r2 / (2.0 * sigma * sigma)).astype(np.float32)
    return vol, sites


def test_show3dvolume_shapes_and_units():
    single = np.random.default_rng(1).random((8, 16, 16), dtype=np.float32)
    w = Show3DVolume(single, sampling=(2.0, 0.5, 0.5), units="A", size="large", view="tilted")
    assert w.volume_shape == [8, 16, 16]
    assert w.panel_count == 1
    assert w.n_pages == 1
    assert w.voxel_size_A == [2.0, 0.5, 0.5]
    assert w.panel_width_px == 600
    assert w.slice_stretch == 1.0
    assert w.render_mode == "isosurface"
    assert w.orthographic is True
    assert w.show_colorbar is False
    assert w.show_axes is False
    assert w.show_markers is False
    assert pytest.approx(w.iso_level) == 0.35

    panels = np.stack([single, single * 0.5], axis=0)
    w2 = Show3DVolume(panels, panel_titles=["Ref", "Recon"], size=420, view="top")
    assert w2.panel_count == 2
    assert w2.panel_titles == ["Ref", "Recon"]
    assert w2.panel_width_px == 420
    assert w2.view == "top"

    paged = np.stack([panels, panels + 0.1], axis=0)
    w3 = Show3DVolume(paged, page_labels=["Run 1", "Run 2"], panel_titles=["Ref", "Recon"])
    assert w3.n_pages == 2
    assert w3.panels_per_page == 2
    assert w3.panel_count == 4
    w3.page_idx = 1
    assert w3.active_panel == 2


def test_show3dvolume_markers_and_detect_atoms():
    vol, sites = _synthetic_lattice_volume()
    init_markers = np.array([[4.0, 8.0, 8.0], [8.0, 16.0, 12.0]], dtype=np.float32)
    w = Show3DVolume(vol, markers=init_markers)
    assert len(w.markers) == 2
    assert w.markers[0]["source"] == "user"

    found = w.detect_atoms(threshold_fraction=0.985, min_distance=3.0, max_peaks=10, apply=True)
    assert found.shape[0] >= 3
    assert any(
        math.hypot(found[i, 0] - sites[0][0], found[i, 1] - sites[0][1]) < 1.0
        for i in range(found.shape[0])
    )
    # Preserves user markers + adds auto markers
    assert any(m["source"] == "user" for m in w.markers)
    assert any(m["source"] == "auto" for m in w.markers)


def test_show3dvolume_traits_validation():
    vol = np.ones((6, 8, 8), dtype=np.float32)
    w = Show3DVolume(vol)
    w.render_mode = "MIP"
    assert w.render_mode == "mip"
    w.render_mode = "isosurface"
    assert w.render_mode == "isosurface"
    w.clip_z = [0.8, 0.2]
    assert w.clip_z == [0.2, 0.8]

    with pytest.raises(Exception):
        w.render_mode = "invalid_mode"
    with pytest.raises(Exception):
        w.view = "oblique_bad"
    with pytest.raises(ValueError):
        Show3DVolume(vol + np.nan)


def test_show3dvolume_state_export_and_free(tmp_path: pathlib.Path):
    vol, _ = _synthetic_lattice_volume((6, 12, 12))
    w = Show3DVolume(vol, title="Volume Check", cmap="viridis")
    w.render_mode = "isosurface"
    w.threshold_floor = 0.22
    w.clip_z = [0.1, 0.9]
    w.turntable = True

    snap = w.state_dict()
    assert snap["_widget"] == "Show3DVolume"
    w2 = Show3DVolume(vol * 2.0)
    w2.load_state_dict(snap)
    assert w2.render_mode == "isosurface"
    assert pytest.approx(w2.threshold_floor) == 0.22
    assert w2.clip_z == [0.1, 0.9]

    html_path = w.export_html(tmp_path / "vol_test.html", encoding="uint8")
    assert html_path.exists()
    text = html_path.read_text(encoding="utf-8")
    assert "Show3DVolume" in text

    w.free()
    assert w.volume_bytes == b""
    assert w.turntable is False
    w.free()  # idempotent


def test_show3dvolume_diff_traits_and_state_roundtrip():
    a = np.ones((4, 8, 8), dtype=np.float32)
    b = a * 2.0
    w = Show3DVolume(np.stack([a, b], axis=0), panel_titles=["A", "B"])
    assert w.show_diff is False
    assert w.diff_mode == "signed"
    assert w.diff_cmap == "RdBu_r"
    assert w.diff_panels == [0, 1]

    w.show_diff = True
    w.diff_mode = "ABS"
    assert w.diff_mode == "abs"
    w.diff_cmap = "seismic"
    w.diff_panels = [1, 0]

    with pytest.raises(Exception):
        w.diff_mode = "invalid_diff"
    with pytest.raises(Exception):
        w.diff_cmap = "not_a_colormap"
    with pytest.raises(Exception):
        w.diff_panels = [0]
    with pytest.raises(Exception):
        w.diff_panels = [-1, 1]

    snap = w.state_dict()
    w2 = Show3DVolume(np.stack([a, b * 0.5], axis=0))
    w2.load_state_dict(snap)
    assert w2.show_diff is True
    assert w2.diff_mode == "abs"
    assert w2.diff_cmap == "seismic"
    assert w2.diff_panels == [1, 0]


def test_show3dvolume_public_export_offline_panels_dataset_and_roi():
    import quantem.widget as qw

    assert "Show3DVolume" in qw.__all__
    assert qw.Show3DVolume is Show3DVolume

    # Per-panel offline uint8 quantization preserves distinct dynamic ranges
    low_panel = np.linspace(0.0, 1.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    high_panel = np.linspace(100.0, 500.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    w_off = Show3DVolume(np.stack([low_panel, high_panel], axis=0), offline=True)
    assert len(w_off._offline_mins) == 2
    assert pytest.approx(w_off._offline_mins[0], abs=1e-4) == 0.0
    assert pytest.approx(w_off._offline_maxs[0], abs=1e-4) == 1.0
    assert pytest.approx(w_off._offline_mins[1], abs=1e-3) == 100.0
    assert pytest.approx(w_off._offline_maxs[1], abs=1e-3) == 500.0

    # Markers at construction turn show_markers=True automatically
    w_mk = Show3DVolume(low_panel, markers=[[1.0, 2.0, 3.0]])
    assert w_mk.show_markers is True

    # Dataset3d adapter integration
    from quantem.widget.adapters.core import make_dataset

    ds = make_dataset(low_panel, name="Adapter Volume", sampling=[1.5, 0.5, 0.5], units=["A", "A", "A"])
    w_ds = Show3DVolume(ds)
    assert w_ds.title == "Adapter Volume"
    assert w_ds.voxel_size_A == pytest.approx([1.5, 0.5, 0.5])

    # Deep copy in state_dict
    snap = w_ds.state_dict()
    snap["clip_z"][0] = 0.42
    assert w_ds.clip_z[0] == 0.0

    # New traits: diff_align, diff_floor, diff_iso_level, show_scale_bar, diff_cmap='icefire'
    w_multi = Show3DVolume(np.stack([low_panel, low_panel * 2.0], axis=0))
    w_multi.diff_align = "gain-offset"
    w_multi.diff_floor = 0.2
    w_multi.diff_iso_level = 0.3
    w_multi.show_scale_bar = False
    w_multi.diff_cmap = "icefire"
    s2 = w_multi.state_dict()
    w_multi2 = Show3DVolume(np.stack([low_panel, low_panel * 3.0], axis=0))
    w_multi2.load_state_dict(s2)
    assert w_multi2.diff_align == "gain-offset"
    assert pytest.approx(w_multi2.diff_floor) == 0.2
    assert pytest.approx(w_multi2.diff_iso_level) == 0.3
    assert w_multi2.show_scale_bar is False
    assert w_multi2.diff_cmap == "icefire"

    # Anisotropic clip-ROI detect_atoms turns show_markers=True
    vol_roi, _ = _synthetic_lattice_volume((14, 24, 24))
    w_roi = Show3DVolume(vol_roi, sampling=(2.0, 0.5, 0.5), units="A")
    w_roi.clip_z = [0.5, 1.0]
    peaks = w_roi.detect_atoms(threshold_fraction=0.985, min_distance=1.5, apply=True)
    assert peaks.shape[0] >= 1
    assert np.all(peaks[:, 0] >= 6.5)
    assert w_roi.show_markers is True

    # Animation presets & auto_hide_controls validate and round-trip via state_dict
    assert w_roi.animation_preset == "showcase"
    assert w_roi.auto_hide_controls is True
    for preset in ("orbit", "rock", "slice_sweep", "cutaway", "iso_sculpt", "showcase"):
        w_roi.animation_preset = preset
        assert w_roi.animation_preset == preset
    with pytest.raises(Exception):
        w_roi.animation_preset = "invalid_preset"
    w_roi.auto_hide_controls = False
    snap_anim = w_roi.state_dict()
    w_anim = Show3DVolume(vol_roi)
    w_anim.load_state_dict(snap_anim)
    assert w_anim.animation_preset == "showcase"
    assert w_anim.auto_hide_controls is False
