# HTML export

`quantem.widget` supports three sharing paths:

1. **Widget-level HTML** (`widget.export_html(...)`): standalone offline viewer (single HTML file, or folder with `.qem`/H5 data).
2. **Notebook HTML** (`jupyter nbconvert --to html notebook.ipynb`): full notebook with saved state.
3. **GitHub preview** (`widget github notebook.ipynb --no-execute`): static image snapshots on a copy (never overwrite canonical tutorials).

> WebGPU requires a secure context (`https://`, `localhost`, or `file://`). Open exported files from local disk or serve over HTTPS; see [Viewing exported HTML on mobile](../maintainer/viewing-html-on-mobile.md).

## Python contract

Every export-capable widget exposes `export_html(path=None, *, title=None, ...)` returning `pathlib.Path`, creating parent directories, and updating `widget.export_status`. Pages bundle the ipywidgets HTML manager (~1.2 MB gzipped) so they run without Python or network access. `encoding="uint8"` stores display-scaled data; `image_bin` mean-bins explicitly (nothing is binned or quantized unless requested).

| Widget | Python API | Encoding | Downsample / notes |
|---|---|---|---|
| Show1D | `export_html(path=None, *, title=None, image_bin=None)` | `full` | `1, 2, 4, 8` (NaN-aware area mean for linked 2D snapshots) |
| Show2D | `export_html(path=None, *, title=None, encoding="full", image_bin=None, max_mb=80)` | `full`, `uint8` | `1, 2, 4, 8` (`uint8` only); refuses above `max_mb` unless `max_mb=None` |
| Show3D | `export_html(path=None, *, title=None, encoding="full", image_bin=None, max_mb=80)` | `full`, `uint8` | `1, 2, 4, 8` (`uint8` only); refuses above `max_mb` unless `max_mb=None` |
| Show3DSlices | `export_html(path=None, *, title=None, encoding="full")` | `full`, `uint8` | packs against global range |
| Show3DVolume | `export_html(path=None, *, title=None, encoding="full")` | `full`, `uint8` | preserves preset, clip box, and 3D diff settings |
| Show4DSTEM | `export_html(path=None, *, title=None, dtype="uint8", detector_bin=1, scan_bin=1, export_kind="interactive", dataset_scope="unhidden")` | `uint8`, `uint16` | mean bin (`1, 2, 4, 8`); `report` writes static PNG pages, `interactive` packs counts (max 2 GiB) |
| ShowReconstruction / ShowDirect | `export_html(path)` | — | standalone interactive HTML snapshot |
| ShowSearch | `export_html(path)` | — | standalone search report HTML |
| ShowPDF | `export_html(path=None, *, title=None, mode="single", encoding="full", downsample=None)` | `full`, `uint8` | `uint8` embeds radial profiles for browser recompute |
| DiffractionSim | `export_html(path=None, *, title=None, presets=None)` | `full` | embeds crystal reflections, Kikuchi ref, and `presets=` |
| ShowPtycho | `export(path)` | folder | folder over exact BF counts built on WebGPU |

## HTML export button (`HtmlExportMixin`)

| Trait | Direction | Purpose |
|---|---|---|
| `export_enabled` | Python -> JS | Show or disable export UI |
| `export_request` | JS -> Python | JSON request (`encoding`/`mode`, `id`, `filename`, `download`) |
| `export_status` | Python -> JS | Progress, saved size, or error |
| `export_payload` | Python -> JS | HTML bytes for browser save/download |
| `export_payload_id` | Python -> JS | Echoes request `id` for single-shot download |
| `export_filename` | Python -> JS | Suggested download filename |

Once saved, widgets send `{"mode": "clear"}` to free `export_payload`. Requests without `download` write directly to Python's default working path.

## Show4DSTEM report vs interactive vs folder CLI

- `export_kind="report"` (default for large multi-master reviews): self-contained PNG virtual-image pages + representative DPs; no raw 4D payload.
- `export_kind="interactive"` (`dtype="uint8"` browse / `dtype="uint16"` count-preserving): embeds binned raw 4D counts for offline WebGPU ROI recompute.
- CLI WebGPU folder (`widget show4dstem /data/session --backend webgpu --html`): writes `index.html`, `Show4DSTEM.command`, `.viewer/`, and anonymous H5 links beside the page so native detector counts stream directly.

See [Show4DSTEM export recipes](../tutorials/show4dstem_export.md) for copyable recipes.

## Implementation checklist

- Public `export_html(...) -> pathlib.Path` updating `export_status` with size and encoding.
- Inherit `HtmlExportMixin` and override `_html_export_options(...)`, `_default_html_export_path(...)`, and `_export_mode_label(...)`.
- Use `_clone_for_html_export(...)` when export needs packed/trimmed state, written via `write_widget_html`.
