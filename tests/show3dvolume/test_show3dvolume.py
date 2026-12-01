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
