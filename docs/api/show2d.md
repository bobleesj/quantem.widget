# Show2D

2D image and comparison gallery viewer with per-panel frame stacks, histogram contrast, FFT, ROIs, line profiles, overlays, and calibrated scale bars. See the [Show2D tutorial](../tutorials/show2d) and [Advanced Show2D](../tutorials/show2d_advanced) for worked examples.

## Reference

Constructor keywords control grid size (`size="small"|"medium"|"large"|"xlarge"`, corresponding to 300/450/600/900 CSS px), `columns=3`, or `rows=` (computed when columns is omitted).

```{eval-rst}
.. autoclass:: quantem.widget.show2d.Show2D
   :members:
   :show-inheritance:
```

## Interactive controls

| Control | Trait | Effect |
|---|---|---|
| Colormap | `cmap`, `panel_cmaps`, `panel_cmaps_memory` | Color map shared by default, or per-panel when unlinked |
| Contrast / Log / Flip | `vmin`, `vmax`, `auto_contrast`, `contrast_preset`, `log_scale`, `value_flip` | Display intensity mapping (raw data and stats unchanged, except `value_flip` inverts both) |
| Smooth | `smooth`, `fft_smooth` | Bilinear interpolation (off = nearest-neighbor) |
| Zoom & Pan | `initial_zoom`, `zoom_row`, `zoom_col`, `link_pan` | Wheel zoom about cursor; constructor `zoom=`, `center=(row, col)` |
| FFT | `show_fft`, `fft_window`, `fft_metrics` | Power spectrum (`2.0×` default zoom), Hann window, in-panel sharpness/peak badge |
| ROIs | `roi_active`, `roi_list`, `roi_selected_idx` | Circle/square/rectangle/annular regions in full-res pixels with synced stats & crops |
| Chrome | `mode`, `show_controls`, `controls_collapsed`, `show_title`, `show_stats`, `show_scale_bar` | Display presets and chrome visibility; see [Viewer UI controls](viewer-ui) |
| Titles & Labels | `show_panel_titles`, `panel_title_font_size`, `panel_title_style`, `panel_title_spans` | Per-panel text, `$math$` spans (`λ`, `χ²`), and SVG/chrome typography |
| Annotations & Overlays | `panel_annotations`, `panel_overlays`, `inset_plots` | Positioned text callouts, editable circles/rectangles (`Overlay Edit`), and corner inset curves |
| Scale bar & Gutters | `scale_bar_panels`, `scale_bar_length`, `scale_bar_label`, `scale_bar_style`, `scale_bar_position`, `show_zoom_indicator`, `panel_gap_px`, `inter_panel_gap_color`, `gallery_outer_border_*`, `panel_inner_border_*` | Manuscript figure styling across browser, SVG, and static PNG |
| Flip & Rotate | `image_flips_horizontal`, `image_flips_vertical`, `image_rotations`, `rotation_scope` | Display-only transforms (raw data unchanged) |
| Denoise & Filter | `denoise*`, `frequency_filter*` | Client-side Anscombe/Gaussian denoise and Low/High/Band-pass FFT ring filtering |
| Gallery & Pages | `selected_idx`, `panel_order`, `hidden_panels`, `starred`, `marker_colors`, `marker_style`, `row_markers`, `col_markers`, `panel_frame_indices`, `page_idx`, `panels_per_page`, `page_starred` | Reorder/curate panels, local 3D stack playback, and paged sweeps |
| Diff mode | `diff_mode`, `diff_reference` | Panels rendered as difference relative to reference |

## Key workflows

### Publication SVG typography, overlays, and gutters

Export -> **SVG** writes hybrid SVGs (raster panels + editable vector titles, annotations, overlays, inset plots, scale bars, colorbars, and markers).

- **`panel_title_style`** keys: `font_family`, `font_weight`, `fg`, `outline_color`, `outline_width`, `x`, `y`, `anchor`, `offset`, `align`, `bg`, `border_color`, `border_width`, `pad_x`, `pad_y`, `radius`, `opacity`, `max_width`.
- **`panel_annotations`** items accept `text`, `x`/`y` or `box`, `font_*`, `color`, `outline_*`, `variant` (`"plain"`, `"badge"`, `"pill"`, `"outline"`, `"callout"`).
- **`panel_overlays`** items accept `shape` (`"circle"`/`"rect"`), `center`+`radius` or `box=(r0,c0,r1,c1)` (`coords="relative"` for 0–1), `color`, `fill_color`, `fill_opacity`, `line_width`, `line_style`/`line_dash`, `z_order`.
- **`scale_bar_style`** keys: `font_family`, `font_size`, `font_weight`, `color`, `outline_color`, `outline_width`, `shadow_color`, `bar_height`, `label_gap`, `offset`.

### Denoise and frequency filtering

Both are display-only (raw data, stats, and raw exports are unchanged) and chain in fixed order **Denoise -> Frequency Filter**.
- **Sparse counting maps (EDS)**: `denoise="anscombe", denoise_bin=2, denoise_sigma=8` (Bin 4 / sigma 8–12 for very sparse).
- **HAADF / high-dose**: `denoise="gaussian", denoise_bin=1, denoise_sigma=1.5` (or `"none"`).
- **Frequency filter**: `frequency_filter="lowpass"|"highpass"|"bandpass"` with `cutoff`/`center`/`width` as Nyquist fractions in `(0, 1)`.

### ROIs, state save/restore, and live updates

- `w.roi_list` syncs ROI dicts (`shape`, `row`, `col`, `radius`, `radius_inner`, `width`, `height`, `color`, `line_width`, `highlight`).
- `w.state_dict()` / `w.save(path)` uses the shared `"quantem.widget-state/3"` envelope; restore with `Show2D(images, state=path)`.
- `w.set_image(new_data, labels=...)` updates a displayed viewer in place (mutating the NumPy buffer alone does not sync).

### Local stack panels and paged galleries

- **Mixed 2D/3D list**: passing `[img_2d, stack_3d, ...]` creates per-panel frame sliders/playback (`panel_playback_fps` default 10, max 30 fps) with demand-driven FFT caching and compact `save_state=False` previews. Control via `w.set_panel_frame(label_or_idx, frame)`.
- **Paged galleries**: pass `(pages, panels_per_page, H, W)` or `[{"title": ..., "images": ..., "labels": ...}, ...]`; curate with `w.star_page(i)`.
