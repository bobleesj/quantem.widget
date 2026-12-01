# Performance

Practical rules from interaction and WebGPU regressions across `quantem.widget`.

## Core rules

- **Play and scrub share one owner**: test `tests/browser` in headed Chrome (with WebGPU on and off after `npm run build`), verifying pixel continuity across manual lower-slider drag/release, page scrub, page playback, and autoplay. Retaining the last painted scientific pixels avoids white/black flashes.
- **No Playwright for large live timings**: Playwright's CDP Network domain base64-encodes every websocket frame (slowing a 200 MB stack from ~3 s to ~467 s). Measure live-kernel load timing via raw CDP (Runtime + Input domains only).
- **Separate timing phases**: report Input, Load, Pack/build, First browser paint (`render_total_ms`, `render_python_build_ms`, `render_wire_js_ms`), Interaction latency/FPS, and Export/reopen size. Keep detailed counters in browser `window.__quantemShow*Perf`, never synced Python traits.
- **Separate preview from committed React state**: route cursor readouts, slider drags, and ROI handles through refs + `requestAnimationFrame` with stable DOM elements (`opacity`/`transform`, `tabular-nums`, `pointer-events: none`), committing traits once on release.
- **One render owner (no duplicate canvas caches)**: Show2D/Show3D/Show3DSlices render live from resident WebGPU buffers (or on-demand CPU fallback), never maintaining competing composite frame caches. Preserve zoom, pan, per-panel contrast, and FFT caches across page switches and browser tab restores (`frame_seq` must never invalidate FFT caches).

## Widget stories & policies

| Widget | Must stay real-time | Proof |
|---|---|---|
| Show1D | Cursor movement, snapshot selection, handoff to Show2D | State tests + browser smoke on snapshot edits |
| Show2D | Zoom/pan, histogram drags, page scrub/play, cached FFT redraws, HTML reopen | `tests/browser` HTML suite + real 4K notebook |
| Show3D | Frame/page scrub & play, remote-tunnel drag preview, independent contrast, FFT return hits, GIF/HTML | `tests/browser` + live Jupyter tunnel |
| Show3DSlices | Slice/oblique drags, orthogonal plane sync, cached oblique FFT redraws | Browser smoke for slice/oblique alignment |
| Show4DSTEM | Scan cursor, detector drags, BF/ABF/ADF, compare pages, multi-master views | `tests/browser/test_show4dstem_live.py` + `scripts/e2e_fresh.py` |
| ShowPDF | Mask paint, probe/line drag, slider commits, HTML recompute | Focused pytest + NumPy parity Vitest + `tests/browser` |

- **Show4DSTEM backend & GPU memory**: `quantem.gpu.io.load` keeps encoded counts on GPU; GPU memory belongs to the loaded acquisition/session, never add fake "free GPU" controls that bypass backend ownership.
- **Show3D `display_bin` honesty**: `display_bin > 1` downsamples transferred pixels (prefer `display_bin` keeping exports <= 100–150 MB); disclose native vs binned shape explicitly.
- **FFT metric labels**: compute from the cached FFT magnitude keyed strictly by scientific inputs (never UI toggles) and verify against `js/display/fftMetrics.numpy.test.ts`.
- **ShowPtycho WebGPU folder signoff**: record hardware WebGPU adapter (not SwiftShader), native grid (`128`/`256`/`512`/`1024`), reused `.qem` or `bf_columns.*` source, first-use timings, and interactive mean/p50/p95 timings across C10/C12/phi12/rotation/FFT/contrast controls.
