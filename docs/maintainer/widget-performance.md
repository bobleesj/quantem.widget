# Performance

These notes capture interaction bugs that were easy to misread while building
the widgets. Keep this page short and practical: it should explain what went
wrong, how to recognize the pattern, and what to do instead.

## Playback regression gate

Play and scrub must be tested together: dragging the current-frame handle or
either loop endpoint preserves playback intent. Seeking while paused stays
paused. Keyboard seeks preserve the same behavior. A paused frame counter is
not enough evidence; the displayed scientific pixels must keep advancing too.

Drive the exported HTML in a real browser: real pointer/keyboard input,
interior image pixels, no implementation strings, exact frame timing, or FPS
assertions. WebGPU is required; CPU fallback is a failure of this gate.

The opt-in browser tier drives exported Show2D / Show3D pages and a live
Show4DSTEM kernel in headed Chrome, with WebGPU on and forced off, after
`npm run build`:

```bash
QUANTEM_WIDGET_BROWSER=1 DISPLAY=:0 python -m pytest tests/browser -s
```

Keep screenshots, private exports and data outside Git.

## Timing protocol for every widget

Do not time a large live-kernel load through Playwright: it enables the CDP
Network domain, which copies every websocket frame to the driver as base64. A
200 MB Show3D message then took about 467 s instead of about 3 s (2026-10-07).
Drive the page over raw CDP with only the Runtime and Input domains for load
timings; Playwright is fine for interaction checks on small data.

Every widget report should separate loading speed from rendering speed. A fast
loader can still produce a slow browser widget, and a smooth browser widget can
still hide a slow Python data-prep step. When a widget, loader, tutorial, or
release signoff is changed, record these timings in the notebook output,
signoff report, or PR notes:

- **Input**: widget name, data shape, dtype, raw byte size, file count, file
  format, backend, and whether the data were cropped, binned, downsampled,
  quantized, sparsely streamed, or exact.
- **Load**: wall time for the public loader, for example
  ``load(...)``, ``read_image(...)``,
  ``read_images(...)``, or the tutorial loader.
- **Pack/build**: wall time for array stacking, display-bin generation,
  side-index construction, export packing, or other Python work before widget
  construction.
- **First browser paint**: widget timing after the frontend has decoded and
  painted the first useful view. For widgets that expose timing traits, report
  ``render_total_ms``, ``render_python_build_ms``, and
  ``render_wire_js_ms``.
- **Interaction**: FPS or pointer-to-preview latency for the control under
  test. For drag/zoom/scrub workflows, say whether the kernel became busy and
  whether the visible preview moved during the drag or only after release.
- **Export/reopen**: standalone HTML size, export time, reopen time, and
  whether the exported page is exact or reduced.

Prefer ``verbose=True`` in public examples where it helps users debug why a
notebook is slow. Verbose output should be short and copyable. Good output
looks like this:

```text
read_images workers=8: 0.604s for 40 EMD files; dtype=uint16; shape=(4096, 4096)
np.stack: 0.588s; stack=(40, 4096, 4096) uint16; raw=1.25 GiB
Show3D live profile
-------------------
Backend       NVIDIA CUDA workstation
Data          40x4096x4096 | uint16 | 1.25 GiB
Load          604 ms
Pack/prep     588 ms
Widget build  5.47 s

Show3D timing
-------------
Data             40x4096x4096 | uint16 | 1.25 GiB
Render total     5.47 s
Python build     820 ms
Wire + JS paint  4.65 s
Display bin      4x mean
Browser stack    40x1024x1024 | float32 | 160 MiB
WebGPU residency ready | 40/40 frames
```

Do not report only the fastest number. For large data, report the total path a
scientist actually waits for: file IO, Python packing, widget construction,
browser first paint, and the interaction that matters for the workflow. If a
number is measured in a script rather than in JupyterLab or exported HTML, label
it as a script measurement.

Timing traits and debug surfaces should stay stable across widgets:

- ``render_total_ms``: total Python construction through first browser paint,
  when the widget can observe the frontend paint.
- ``render_python_build_ms``: subset spent in Python widget setup.
- ``render_wire_js_ms``: transfer, browser decode, and first paint remainder.
- ``debug=True`` / debug HUD: opt-in browser interaction telemetry. Show2D,
  Show3D, and Show4DSTEM expose a browser-local `Debug UI FPS` badge for quick
  agent and human smoke checks in notebooks and exported HTML. That badge is
  only the browser paint loop; widget-specific debug metrics should separately
  report decode, draw, compute, cache, memory, and interaction-latency costs.

Do not collapse all debugging into one FPS number. A scalable debug surface has
one common metric plus widget-specific metrics:

- **Common**: UI FPS, dropped frames, pointer-to-preview latency.
- **Show2D**: image decode/draw, histogram draw, FFT prep/worker/GPU/post time,
  ROI/profile time, page scrub latency, and panel cache state.
- **Show3D**: embedded-stack decode/upload, resident WebGPU slots, numerical
  source/FFT cache hit/miss, play FPS, frame scrub latency, FFT/FFT-metric
  time, and panel/page state.
- **Show4DSTEM**: diffraction-pattern fetch, virtual-detector compute, detector
  ROI drag latency, compare-grid cache, WebGPU/backend path, and GPU memory.

Keep detailed debug counters browser-local, for example under an existing
`window.__quantemShow*Perf` object. Do not sync high-frequency debug samples
back to Python traits.

## Widget Performance Stories

Use this table as the widget-level user story checklist. It is the maintainer
view of what "fast enough" means before a change is called done. The cloud/CI
path should cover the lightweight protocol and export checks. The local heavy
signoff should cover real private data, browser screenshots, and FPS/cache
evidence.

| Widget | Primary user story | Must stay real-time | Performance proof |
| --- | --- | --- | --- |
| Show1D | Inspect scalar traces, losses, spectra, or per-iteration diagnostics while deciding which image view to open. | Cursor/readout movement, snapshot selection, and handoff to Show2D. | Lightweight state tests plus browser story when handoff or snapshot rendering changes. |
| Show2D | Compare one image or many related images, often 4K microscopy outputs, with zoom, pan, histogram, FFT, profile, pages, and export. | Zoom/pan, histogram controls, page slider/play, hidden panels, FFT redraws after first compute, and HTML reopen. | `tests/browser` tier for exported HTML; a real-data notebook run for 4K panels. |
| Show3D | Scrub or play time series, focal stacks, iterative reconstructions, and multi-panel comparisons without rebuilding the widget. | Frame scrub/play, remote-tunnel drag preview with native restoration, page slider/play, hidden panels, independent panel contrast, FFT return-scrub cache, FFT metric labels, GIF/HTML export. | `tests/browser` tier; a live Jupyter tunnel run; exported HTML profile for existing reports; animation smoke for GIF. |
| Show3DSlices | Browse volume slices and orthogonal views with synchronized crosshair/plane controls. | Slice sliders, crosshair movement, oblique line endpoint/body drags, side-plane redraw, oblique FFT redraw during line drag, FFT return-scrub cache hits for slice/oblique sliders, histogram controls, FFT/log/smooth toggles, and export reopen. | Browser smoke plus focused visual story when slice/crosshair/oblique-line behavior changes. |
| Show4DSTEM | Inspect diffraction patterns and virtual images from real 4D-STEM datasets without loading unnecessary data. | Scan-position movement, detector drag, BF/ABF/ADF updates, compare pages, multi-master sessions over encoded acquisitions, and export reopen. | `tests/browser/test_show4dstem_live.py` drives a live kernel on the gold dataset; `scripts/e2e_fresh.py` checks a fresh wheel on a real master. Lightweight CI checks only the protocol. |
| ShowPDF | Compute pair distribution functions for scan regions of an amorphous 4D-STEM dataset and tune the reduction. | Mask paint, probe drag, line drag, slider commits (each reruns the background fit and transform), line-scan stack rebuilds, and the exported file's in-browser recompute. | Focused pytest plus the NumPy parity Vitest; the `tests/browser` tier for exported HTML when export or the in-browser recompute changes. |

## Show3D remote tunnel scrub contract

Remote Jupyter is a first-class production path for Show3D: the browser may be
on a laptop while the kernel, native source data, and CUDA device live on a
workstation reached through `ssh -L`. Show3D sends one display-resolution stack
during construction and keeps interaction browser-local after WebGPU upload.

## Show3D direct-display no-blank contract

The Show3D canvas is rendered directly from the selected frame and the selected
panel's state. Do not introduce a browser-side prebuilt canvas/composite display
cache or a second display-state machine: those paths have repeatedly let page,
frame, contrast, and zoom disagree. Decoded source frames and numerical FFT
results may be cached when their keys are scientific inputs, but a numerical
cache must never independently decide which pixels, contrast, or transform are
shown.

Page play, frame autoplay, keyboard steps, Page slider changes, manual
frame-slider drag, and release can each use different handlers. A fix that
covers autoplay does not prove manual scrubbing is safe. Keep these rules:

- One renderer owns every panel paint from the current frame plus that panel's
  current display state.
- Retain the last complete scientific pixels until the next direct paint is
  ready. Do not `clearRect`, hide the GPU canvas, or fill the viewport with an
  inter-panel color unless replacement scientific pixels are painted in the
  same task.
- Preserve zoom/pan across a page change, without recomputing or copying a
  different panel's contrast, colormap, Smooth state, or selection.
- With linking off, a histogram edit writes only the addressed panel state;
  with linking on, the propagation is explicit and testable.
- Coalesce manual frame-slider pointer events with `requestAnimationFrame` and
  commit the Jupyter trait once on release. `avg_window=1` is the raw-frame
  interactive default. When opt-in temporal averaging is active,
  average the already-resident frame slots on WebGPU; do not upload or sum the
  window again on the JavaScript thread for every pointer sample.

Browser signoff must include transition-time screenshots or equivalent pixel
sampling during manual lower-slider drag/release, Page slider scrub, Page play,
and frame autoplay. Scan for both white and black spikes in the scientific
canvas area; a final nonblank screenshot is not enough.

### Mistake log: do not reintroduce the display cache casually

The retired display-cache path combined prebuilt frame canvases, asynchronous
page preparation, and independent contrast/zoom state. Under normal scientist
actions it produced stale frames, blinking contrast, cross-panel edits, and
blank canvases. Any proposal to reintroduce it requires a dedicated issue,
one rendering owner, live-Jupyter plus fresh-export visual proof, and the
independence/no-blank checks of the `tests/browser` tier.

Native source arrays remain unchanged in Python. `display_bin=1` (native pixels)
is the default; `display_bin=2`, `4`, ... are explicit user choices that shrink
the transfer and GPU memory, and each prints one line naming the factor and the
way back to native pixels. The widget must report native shape/bytes, display bin, display
shape/bytes, upload progress, and whether hardware WebGPU residency succeeded.
Do not silently crop or claim that a binned browser stack contains native
pixels. Scientific export methods continue to use the native Python arrays.

Frame scrub, playback, contrast, colormap, Smooth, log/linear, zoom, and pan
must select or repaint resident WebGPU data without another Jupyter Comm
transfer. A software adapter is not treated as hardware WebGPU; the existing
on-demand CPU/canvas renderer is the functional fallback.

For Show2D and Show3D FFT specifically, the first compute may be expensive.
Once a frame, panel set, ROI, and windowing state has been computed, returning
to it must be a cache hit. A return scrub should increase hit counters while
misses and compute counters stay unchanged. Do not put traitlet delivery
counters such as `frame_seq` into FFT cache keys; invalidate the cache when the
data source changes instead.

Browser foreground restore is also a display-only invalidation. A tab switch
may discard a visible 2D canvas or a presented WebGPU texture even though the
scientific data and FFT magnitude caches are still valid. Show2D and Show3D
therefore wait for foreground compositing to settle, then rebuild colormapped
offscreen layers from retained data and re-blit/re-present every visible image,
FFT, inset, and overlay canvas. Tab return must not advance playback, change a
slice/frame index, or rerun an FFT. Verification should require the foreground
repaint signal to advance while FFT miss and compute counters remain unchanged.

Show2D and Show3D print this table once after the browser's first paint when
``verbose=True``. New widgets should provide the same timing hook rather than
inventing a private debug vocabulary.

## Mistake log: Show3D cursor readout pop

Date: 2026-06-30

Symptom: the Show3D cursor readout showed correct row, column, and value text,
but it felt "poppy" during fast mouse movement over multi-panel images. The
label appeared to flash or jump even though the image interaction itself was
working.

What was wrong:

- Mousemove events updated React state directly for every pointer event.
- The cursor readout mounted and unmounted as the pointer crossed valid and
  invalid image regions.
- The label width changed with each row, column, and formatted value, making
  the overlay feel unstable even when the coordinates were correct.
- The bug is a visual performance problem, not a numerical correctness problem,
  so unit tests alone would not catch it.

Fix:

- Route cursor readout updates through `requestAnimationFrame` so rapid pointer
  events collapse to at most one visual update per frame.
- Keep the overlay DOM stable while the cursor is active, and fade it with
  `opacity` / `transform` transitions instead of relying on mount/unmount.
- Use tabular numeric text and a minimum label width so value changes do not
  resize the label every frame.
- Keep pointer overlays `pointer-events: none` unless the user is deliberately
  interacting with the overlay control.
- Drive the widget in standalone HTML or Jupyter and move quickly across the
  canvas before calling the interaction smooth.

Rule for future cursor and hover UI:

- Treat cursor labels, value readouts, drag hints, hover controls, and ROI
  handles as high-frequency UI.
- Do not update React state on every raw `mousemove` or `touchmove` when the
  update is only for a visual overlay.
- Prefer refs plus `requestAnimationFrame` for the preview path, then commit
  stable widget state only when needed.
- Avoid popping overlays in and out of the DOM. Keep one stable element when
  possible and animate opacity or transform.
- If an overlay is hidden, make sure it does not steal pointer events from the
  scientific image underneath.

## Mistake log: Show3D standalone HTML had two render owners

Date: 2026-07-09

Symptom: a standalone exported Show3D HTML report looked correct when the user
dragged the frame slider by hand, but the same packed multi-panel view could go
blank or show stale/empty panels while `Play` was active. Pausing or manually
scrubbing made the panels look correct again, which made ordinary after-pause
screenshots misleading.

What was wrong:

- The standalone offline playback path was not always the same as the manual
  scrub path.
- Packed multi-panel HTML maintained a prebuilt canvas for every frame while
  also uploading the same stack to WebGPU.
- The canvas cache and resident WebGPU display could race during
  opacity/display handoff, especially when GPU work presented one frame after
  JavaScript state changed.
- The duplicate cache also repeated per-panel contrast, colormap, transform,
  and visibility logic, so the two renderers could disagree.
- Testing only a paused frame, a slider drag, or a unit test misses the bug.

Current fix:

- Use the one resident WebGPU stack for both float32 live widgets and uint8
  standalone exports whenever hardware WebGPU is available. A uint8 export is
  decoded once before upload.
- Do not build a second per-frame composite canvas cache. If hardware WebGPU is
  unavailable, draw the requested frame on demand through the existing
  CPU/canvas fallback.
- Preserve per-panel contrast during playback. Do not fall back to a global
  packed-frame range for BF/DF/DPC/direct ptychography/COM panels with different physical
  scales.
- Test both visible play controls: page playback (`Play pages`) and frame
  playback (`Play`, `Play forward`, or reverse controls).

Required verification for future changes:

- Build the local widget checkout before exporting with `npm run build`, and
  run the notebook from that checkout rather than an installed release.
- Regenerate the standalone HTML after the code change; the exported file embeds
  the widget bundle.
- Open the regenerated HTML in a real browser and capture screenshots while
  playback is actively running, not only after pause.
- Compare active playback against manual slider dragging on the same page and
  frame family.
- Check browser console errors and run the report smoke script when a report
  harness exists.

## Policy: Show4DSTEM backend and memory ownership

For Show4DSTEM performance reports, always separate three surfaces:

- **Python backend work**: file loading, virtual detector computation on the
  encoded storage, bounded reads, export packing, and any live kernel-backed
  recompute. Record whether this used CUDA, MPS, or a CPU reference.
- **Browser interaction**: canvas rendering, pointer events, layout, and WebGPU
  work in live Jupyter or exported HTML. Record the browser and WebGPU adapter.
- **Saved/exported artifacts**: standalone HTML or HTML plus a data folder,
  which should not require Python, Torch, CUDA, or MPS after export.

On CUDA and Apple Silicon alike, `quantem.gpu.io.load` keeps each acquisition
ANS encoded on the GPU at full detector resolution, and Show4DSTEM opens it as
a bounded view. Scientific detector compute must fail clearly instead of
falling back to CPU.

Multi-master `load([masters])` returns one encoded acquisition per master after
all of them have loaded.

GPU memory belongs to the backend data object and Python session, not the
visual widget alone; a viewer opened from a path owns and closes the
acquisition it loaded. The viewer should avoid leaking buffers and should keep
saved state compact, but freeing GPU memory should be handled by backend/session
lifecycle: delete or replace the loaded data object, clear references, use a
backend-specific cache cleanup utility if one exists, or restart the kernel. Do
not add or test a misleading "free GPU" viewer button unless it explicitly
reports backend ownership and delegates to a documented backend cleanup path.

## Show3D policy

- Show3D currently does not have Show2D-style full-resolution tile streaming on
  zoom. ``display_bin=N`` is therefore a real display tradeoff, not just a
  transport optimization.
- For heavy multi-panel movies and exported HTML, prefer an explicit
  ``display_bin`` that keeps the exported display payload below roughly
  100-150 MB. In the audited 12 x 32 x 2K case, ``display_bin=4`` was practical
  and ``display_bin=2`` was not.
- If native pixels are required in Show3D, use ``display_bin=1`` in a live
  workflow that can tolerate the larger transfer and memory cost, or create a
  separate high-resolution focused view. Do not claim that a binned Show3D
  export can zoom back to exact native pixels.
- A future Show3D LOD design should mirror Show2D: first show a binned preview,
  then stream exact full-resolution tiles for the visible panel/frame window on
  zoom. Until that exists, docs and UI copy must be explicit about the tradeoff.

## FFT metric label policy

- FFT quality labels are useful for live microscopy because they make peak
  sharpness and reciprocal-space signal quality visible without opening another
  panel. They must stay cheap enough to leave playback and pointer interaction
  smooth.
- Compute FFT quality metrics from the cached FFT magnitude. Do not run a
  second FFT for a label.
- Cache the label by scientific inputs: FFT magnitude version, FFT dimensions,
  sampling, units, crop, and panel grid. Do not include Stats/Profile toggles,
  toolbar visibility, hover labels, or other display chrome in the metric cache
  key.
- Keep the label as a stable overlay inside the FFT image, using the same
  compact white-on-image style as panel labels. Do not add a separate stats row
  for the metric unless the user explicitly asks for a detailed readout.
- Verify correctness with a deterministic NumPy parity test before trusting the
  browser label. The current test is ``js/display/fftMetrics.numpy.test.ts``.
- Verify performance with browser counters: zero FFT compute growth and zero
  FFT metric compute growth while toggling the Stats UI.

## Rule: high-FPS draggable selectors

Origin: high-frequency band/ROI drags computed maps quickly, but the band
still lagged behind the pointer because every mousemove went through committed
React state and the performance HUD timed compute and draw, not
pointer-to-preview latency.

- Separate preview interaction from committed state.
- Use refs and CSS transforms for per-pointer-frame visual feedback.
- Do not call the interaction real-time based only on compute timings. Drive it
  in the in-app browser and judge pointer-to-preview response.
- Avoid Python/kernel round trips and notebook model saves during drag.
- Recompute expensive data on a throttle or on commit unless the computation is
  genuinely required for the next visual frame.
- If the user expects a derived overlay, map, or spectrum to move while dragging,
  that derived view is part of the preview and must be updated live through the
  fastest available scheduler.
- Keep all redundant views of the same selection synchronized during preview:
  the plot band, bottom slider handles, text readout, and derived overlay should
  move as one interaction.

This applies to Show4DSTEM detector masks, Show2D contrast controls, and any
future draggable selector that needs to feel attached to the pointer.
