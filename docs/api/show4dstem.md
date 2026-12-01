# Show4DSTEM

Interactive 4D-STEM diffraction and virtual-image viewer with live acquisitions, side-by-side comparisons, direct ptychography, and offline HTML/WebGPU export.

```python
from quantem.widget import Show4DSTEM, read_4dstem

viewer = Show4DSTEM(read_4dstem(path))                                   # single acquisition
viewer = Show4DSTEM(read_4dstem(path), scan_region=(128, 384, 128, 384)) # scan crop
viewer = Show4DSTEM(read_4dstem([p1, p2, p3]), compare_columns=3)        # multiple grid
viewer = Show4DSTEM("/data/session/scan_master.h5")                      # by master path
viewer = Show4DSTEM(array, offline=True)                                 # offline-ready HTML
viewer.export_html("show4dstem.html")
```

## Input resolution & backend ownership

`Show4DSTEM` selects its backend from the input:
- **Path (`*_master.h5`, `.qem`, HDF5, `.npy`)** or `quantem.gpu.io.Dataset4dstem`: keeps data ANS-encoded on the GPU when `quantem.gpu` + CUDA/MPS are available; otherwise reads densely into host memory on `device=` (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`) and refuses files exceeding 80% of available RAM rather than silently binning.
- **Array / Torch tensor / core Dataset4dstem**: stays on its device; virtual images and ROI reductions compute in integer sums divided once in `float64`, matching `quantem.gpu`.
- **Memory lifecycle**: `viewer.free()` / `viewer.close()` release acquisitions opened by `Show4DSTEM(path)`; caller-owned `io.load(...)` datasets must be closed explicitly by the caller.

Pre-computing disk geometry skips auto-detection:
```python
from quantem.gpu import detector, io
loaded = io.load(path)
disk = detector.bright_field_disk(detector.mean(loaded))
Show4DSTEM(loaded, bright_field_center_px=disk.bright_field_center_px, bright_field_radius_px=disk.bright_field_radius_px)
```

## Live folders & direct ptychography

- **Live watch**: `viewer = Show4DSTEM.live("scans", latest=2)` polls for completed masters (`pattern="*.qem"` for QEM). `stream_follow = False` locks the current selection; `viewer.close()` stops watching.
- **Direct ptychography**: click **Direct Ptycho** or call `viewer.direct_phase(tilt=True, trials=200, refinement="auto", seed=0)`. Model-based tilt-corrected fitting is the default; **Lock C10** / **Lock C12** pin coefficients during search. Fitted traits (`direct_C10_nm`, `direct_C12_nm`, `direct_phi12_deg`, `direct_scan_detector_rotation_deg`) download as `*_direct_calibration.json` (`"quantem.show4dstem-direct-calibration/5"`). Pair with `ShowPtycho.live(viewer)` for live ptychography below the viewer.

## Multiple grid & scan selection

- `view_mode="multiple"` (`compare_dp_mode="average"|"selected"|"all"`, `compare_columns`, `compare_max_panels`, `compare_group_mode="paged"|"all"`). Curation traits `compare_panel_order`, `compare_hidden_panels`, and `compare_starred_panels` persist across `state_dict()` and exports.
- **Scan region readback**: select **Rect** in Virtual Image ROI, then read `r0, r1, c0, c1 = viewer.selected_scan_region()` (exclusive stops relative to displayed scan).

## Export modes & WebGPU HDF5 folder

See [HTML export](html-export) and [Show4DSTEM export recipes](../tutorials/show4dstem_export.md) for full details and CLI recipes.

| Export mode | Contents | Use when |
|---|---|---|
| `export_kind="report"` | Page-aware static PNG virtual images + representative DPs | Multi-master screening and sharing without raw 4D payloads |
| `export_kind="interactive"` | Binned raw 4D array (`dtype="uint8"` browse, `"uint16"` count-preserving) | Offline WebGPU ROI exploration (`scan_bin`, `detector_bin` use mean binning) |
| CLI `--backend webgpu --html` | `index.html`, `Show4DSTEM.command`, `.viewer/`, and anonymous `dataset_NN_*.h5` links | Standalone HDF5 browsing at native detector sampling |

Optional browser loader globals (`__QT_H5_DECODE_DTYPE`, `__QT_H5_DET_BIN`, `__QT_H5_SCAN_REGION`, `__QT_H5_SOURCE_SCAN_ROWS`/`_COLS`, `__QT_H5_FETCH_WINDOW`, `__QT_H5_DECODE_QUEUE`, `__QT_H5_LOCAL_GROUP`, `__QT_H5_LOCAL_WORKERS`) can be injected before the bundle.

## Reference

```{eval-rst}
.. autoclass:: quantem.widget.show4dstem.Show4DSTEM
   :members: live, selected_scan_region, export_html, direct_phase, apply_preset, state_dict, save, load_state_dict, free, close, pattern, virtual_image
```

## Interactive controls

For signed differences, set symmetric bounds: `viewer.dp_vmin, viewer.dp_vmax = -10.0, 10.0` (restored via `None`). Setting `offline=True` enables browser-local updates with no Python round trips.

| Control | Trait | Expected effect |
|---|---|---|
| Detector center / radius | `pos_row`, `pos_col`, `bright_field_center_*_px`, `bright_field_radius_px` | Recomputes virtual image and detector circle |
| Detector ROI mode | `roi_mode`, `roi_active`, `roi_radius_inner`, `roi_radius` | Point / BF / Square / Rect / Annular detector |
| Virtual-image ROI | `vi_roi_mode`, `vi_roi_center_row`, `vi_roi_center_col` | Averages diffraction inside scan ROI |
| FFT & Smooth | `show_fft`, `fft_window`, `vi_smooth` | Virtual-image power spectrum and bilinear VI smoothing (DP stays nearest-neighbor) |
| Multiple grid | `view_mode`, `compare_columns`, `compare_dp_mode`, `compare_group_mode`, `compare_panel_order`, `compare_hidden_panels`, `compare_starred_panels` | Synchronized side-by-side comparison grid |
| Chrome | `mode`, `show_controls`, `controls_collapsed`, `show_title`, `show_stats`, `show_scale_bar`, `scan_sampling_A`, `detector_sampling_*` | Shared presets and calibration overlays |
