# Advanced

Deeper workflows built around common microscopy and review tasks:

- **Advanced Show2D** - dense comparison galleries with rich math titles, local
  `panel_annotations`, geometric `panel_overlays`, `inset_plots`, SVG figure
  export, and presentation mode in [Advanced Show2D](show2d_advanced.md).
- **Large Show3D reviews** - choose compact uint8 or binned display payloads while
  keeping analysis arrays exact in live Python.
- **Memory management** - estimate load costs, select GPU devices, and free
  memory cleanly in [Memory management](memory_management.md).
- **Comparing reconstructions** - inspect parameter sweeps and convergence stacks
  in [Comparing reconstructions](compare_reconstructions.ipynb).
- **ShowPtycho WebGPU folder viewers** - share direct ptychography aberration
  reviews with compressed BF payloads in [ShowPtycho export](showptycho_export.md).

(large-show3d-reviews)=

## Large Show3D reviews

`Show3D` exports one portable HTML file. Choose the display payload explicitly:

| Review need | Recommended path | What it means |
| --- | --- | --- |
| Email or attach one browseable artifact | `export_html(..., encoding="uint8", image_bin=2)` | Compact review copy with explicit spatial reduction. |
| Preserve the current display shape | `export_html(..., encoding="uint8", image_bin=1)` | One portable HTML using display-scaled uint8 data. |
| Recompute, stream fresh frames, or inspect exact backend arrays | Live Jupyter widget | Python owns the arrays and the browser remains interactive. |

```python
from quantem.widget import Show3D

w = Show3D(
    raw_stack,
    tikhonov_stack,
    tv2_stack,
    panel_titles=["raw", "Tikhonov", "TV2"],
    title="Denoise stack review",
    display_bin=1,
    link_contrast=False,
)
w.export_html(
    "denoise_review.html",
    encoding="uint8",
    image_bin=1,
)
```

Large exact float32 files can exceed browser limits. Prefer `uint8` with an
explicit `image_bin` for visual handoff, and keep exact multi-gigabyte analysis
in the live notebook widget.

## Show3D panel annotations and overlays

On multi-panel `Show3D`, target specific panels by index or `panel_titles` so
labels and shapes stay attached to each panel while scrubbing or playing:

```python
from quantem.widget import Show3D

Show3D(
    raw_stack,
    denoised_stack,
    residual_stack,
    panel_titles=["raw", "denoised", "residual"],
    panel_annotations=[
        {"panel": "raw", "text": "input", "position": "top-left"},
        {
            "panel": "residual",
            "spans": [{"text": "χ² "}, {"text": "high", "color": "#f87171"}],
            "x": 0.5,
            "y": 0.18,
            "anchor": "top-center",
        },
    ],
    panel_overlays={
        "raw": {"shape": "circle", "center": (96, 88), "radius": 14},
        "denoised": {
            "shape": "rect",
            "box": (48, 58, 126, 146),
            "color": "#facc15",
            "fill_color": "#facc15",
            "fill_opacity": 0.12,
        },
    },
)
```

For full styling options (`panel_annotations`, `panel_overlays`, `inset_plots`,
rich math spans, and publication SVG export), see [Advanced Show2D](show2d_advanced.md).

```{tableofcontents}
```
