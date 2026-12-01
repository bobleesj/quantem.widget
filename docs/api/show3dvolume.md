# Show3DVolume

Interactive WebGPU 3D volume studio for single, multi-panel, and paged volumes
with locked multi-panel cameras, alpha / MIP / shaded isosurface rendering,
solid 2D cutaway cross-sections, 3D difference mapping, and one-click animation
presets with automatic showcase playback.

## Reference

```{eval-rst}
.. autoclass:: quantem.widget.Show3DVolume
   :members:
   :show-inheritance:
```

## Interactive controls

| Control | Trait | Expected effect |
|---|---|---|
| Render mode | `render_mode` | Switches between `"alpha"`, `"mip"`, and `"isosurface"` WebGPU raymarching |
| Orthographic toggle | `orthographic` | Switches between orthographic projection and perspective view |
| Iso / Opacity / Floor / Gamma | `iso_level`, `volume_opacity`, `threshold_floor`, `gamma` | Tunes the active transfer function and shaded surface threshold at display rate |
| View presets & roll | `view`, `view_state` | Jumps to `"tilted"`, `"top"`, or `"side"` camera presets, or rolls 90 deg (`1`/`2`/`3`, `R`) |
| Auto Showcase & Presets | `animation_preset`, `turntable`, `turntable_speed` | One-click **Auto** (`"showcase"`) or 6 deterministic choreographies (`Orbit`, `Rock`, `Z-Slice Sweep`, `3D Cutaway`, `Iso Sculpt`, `Showcase Tour`) |
| Hide / Auto-hide | `controls_collapsed`, `auto_hide_controls` | Collapses all chrome cleanly or auto-hides toolbars during playback (`H` toggles controls) |
| Colormap, Flip, Log, Auto & Histogram | `cmap`, `flip`, `log_scale`, `auto_contrast`, `vmin`, `vmax` | Adjusts display window and colormap LUT across panels |
| Z stretch & Clip box | `slice_stretch`, `clip_z`, `clip_row`, `clip_col` | Scales depth aspect ratio and carves orthogonal cutaway planes |
| Diff panel | `show_diff`, `diff_mode`, `diff_align`, `diff_cmap`, `diff_panels`, `diff_floor`, `diff_iso_level` | Adds a camera-locked 3D `B - A` or `|B - A|` panel between two panels |
| Atoms & 3D markers | `markers`, `show_markers`, `marker_size` | Runs 3D DoG peak detection and measures inter-marker distances in Angstroms |
| Export menu | `export_request`, `export_status` | Exports PNG snapshots, GIF/MP4 animations, or standalone HTML (`encoding="full"` / `"uint8"`) |
