# ShowPtycho

Interactive aberration, sample-tilt, and phase viewer for `quantem.gpu.DirectPtycho` sessions or static 2D real/complex arrays.

| Input | Shown | Notes |
|---|---|---|
| 2D real array | Phase, FFT, histograms, scale bar (`sampling`, `units`) | Aberration sliders, Save, pins, sweeps disabled (no session) |
| 2D complex array | Above + Amplitude and complex HSV panels | Same as above |
| `quantem.gpu.DirectPtycho` | Live Phase, FFT, aberrations, sample tilt, local tilt, sweeps, Save & `export()` | Fits in `quantem.gpu`; float32 transport preserves source dtypes |

## Direct ptychography workflow & methods

```python
from quantem.gpu import DirectPtycho, io
from quantem.widget import ShowPtycho

ptycho = DirectPtycho(io.load("scan.qem"))
ptycho.run()
viewer = ptycho.show(local_tilt=True, show_fft=True, save_dir="direct-results")
```

- **Default fit** (`ptycho.aberrations()`): model-based, fifth-order joint refinement with sample tilt (`tilt_mrad` / `sample_tilt_mrad`) and depth spread (`depth_spread_nm`) — use `search="primary", tilt=False` for untilted controls. `Tilt correction` switch toggles zero-tilt preview (`viewer.tilt_correction = False`) without altering the saved fit.
- **Reconstruction methods**: `"phase_of_mean"` (default CUDA/MPS), `"phase"`, or `"complex"` (live CUDA regularization with `phase_damp`, `amplitude_damp`, and `smoothness_inv_A`).
- **Output sampling**: `Auto` picks the smallest supported grid up to `4×` via `direct_auto_upsample` (`2 * semiangle / wavelength`); `upsample=8` is explicit in Python or **View settings**. Native-grid fitting and calibration remain unchanged.
- **Crop & Refit**: with a readable master path (`ptycho.source_path`), **Crop** draws a scan rectangle (>=32 px/axis) and **Refit (200 trials)** fits only that region from encoded storage.
- **Live watch**: `ptycho = ShowPtycho.live(show4dstem_viewer)` tracks scans from `Show4DSTEM.live(...)`; drag the dashed box or assign `ptycho.scan_region = (...)`, save/load per scan via `ptycho.save()` / `ptycho.load()`.
- **Local tilt regions**: enable `local_tilt=True`, draw up to 64 rectangles (`>=32` samples/axis), and click **Fit Regions** (`viewer.fit_regions(trials=...)`). Read snapshots via `viewer.regions`, `viewer.ptycho_parameters`, `viewer.region_fits`, `viewer.region_images`, and `viewer.calibration(region=..., include_phase=True)`.
- **Diagnostics**: `compute_loss=False` by default for speed; set `compute_loss=True` to evaluate reconstruction loss.

## Calibration units, schemas & folder export

- Keys carry units (`C10_nm`, `C12_nm`, `phi12_deg`, `scan_detector_rotation_deg` in `[0, 360)`, `scan_sampling_A`, `detector_sampling_mrad`). Legacy `/4`–`/8` calibration and `/1`–`/5` star files upgrade once via `scripts/rewrite_direct_calibration.py`.
- `viewer.export("scan_review")` writes `index.html`, `ShowPtycho.command`, `snapshots/` (`manifest.json`, `cal.json`, `snapshots.json`), and `source/` (`acquisition.qem` or `bf_columns.*`). Browser WebGPU reconstructs from all active BF pixels directly (`128`, `256`, `512`, `1024` grids) with zero Python round trips. Press **Save** in Chromium (File System Access API) or via `ShowPtycho.command` to update `snapshots/` in place.
- See [HTML export](html-export) and [H5/QEM to myptycho](../tutorials/showptycho_to_myptycho.ipynb) for standalone export and iterative handoff.

## Reference

```{eval-rst}
.. autoclass:: quantem.widget.showptycho.ShowPtycho
   :members: live, export
```

## Interactive controls

| Control | User effect | Expected behavior |
|---|---|---|
| C10 / C12 / phi12 / Rotation | Tune aberrations & rotation | Reconstructs phase via cached spectra; status shows UI/GPU time |
| Tilt correction / Sample tilt | Adjust or toggle tilt & depth | Reconstructs phase with/without fitted sample tilt and depth spread |
| FFT toggle / colormaps / histograms | Change display mapping | Repaints panels client-side without recomputing reconstruction |
| Flip (`display_negate_phase`) | Negate phase sign | Display-only inversion; fitted parameters unchanged |
| Save / Star | Persist `calibration.json` or pin | Stores full-BF calibration/snapshot state |
