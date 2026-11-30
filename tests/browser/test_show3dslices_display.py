"""Show3DSlices in an exported page on the hardware adapter.

The overlays drawn over the slice panels (oblique cut and crosshair, scale bar,
colorbar) keep a backing store at the screen's device pixel ratio, so they stay
sharp on HiDPI screens. Align fits the drift of the volume on WebGPU and
reports the slopes alignment.py computes for the same volume. The 3D view
says that it samples an 8-bit copy of the volume. A page saved with Align on
opens aligned, with its Top panel drawn, and each page shows its own fit; the
controls stay inside a 390 px phone.
"""

import io
import re

import numpy as np
import pytest
from PIL import Image

from quantem.widget.show3dslices.alignment import estimate_global_slice_alignment

pytestmark = pytest.mark.browser

SLICE = 'canvas[data-quantem-scientific-output="show3dslices-slice-{axis}"]'
ROW_DRIFT, COL_DRIFT = 0.8, -0.45


@pytest.fixture(scope="module")
def drifting_volume() -> np.ndarray:
    """A textured plane on a ramp, shifted by an exact sub-pixel amount per slice (FFT phase ramp)."""
    depth, size = 12, 96
    rows, cols = np.indices((size, size)).astype(np.float64)
    plane = (np.sin(rows / 3.1) + 0.7 * np.cos(cols / 4.7) + 4.0 * np.exp(-((rows - 34) ** 2 + (cols - 40) ** 2) / 80.0)
             + 0.05 * rows + 0.3 * np.random.default_rng(0).standard_normal((size, size)))
    spectrum = np.fft.fft2(plane)
    freq = np.fft.fftfreq(size)
    return np.stack([np.fft.ifft2(spectrum * np.exp(-2j * np.pi * (freq[:, None] * z * ROW_DRIFT + freq[None, :] * z * COL_DRIFT))).real
                     for z in range(depth)]).astype(np.float32)


@pytest.fixture(scope="module")
def exported(drifting_volume, browser_out) -> str:
    from quantem.widget import Show3DSlices

    Show3DSlices(drifting_volume, title="drift", sampling=0.5, units="A").export_html(browser_out / "show3dslices_drift.html")
    return "show3dslices_drift.html"


def test_overlays_keep_a_device_pixel_backing_store(exported, chrome, serve, browser_out):
    context = chrome.new_context(viewport={"width": 1600, "height": 1050}, device_scale_factor=2)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)[:300]))
    page.goto(f"{serve(browser_out)}/{exported}")
    page.wait_for_selector(SLICE.format(axis=0), timeout=60_000)
    page.wait_for_timeout(4_000)
    page.screenshot(path=str(browser_out / "show3dslices_dpr2.png"))
    sizes = page.evaluate("""() => [0, 1].flatMap(axis => {
      const image = document.querySelector(`canvas[data-quantem-scientific-output="show3dslices-slice-${axis}"]`);
      return [...image.parentElement.querySelectorAll("canvas")].slice(1).map(overlay => {
        const box = overlay.getBoundingClientRect();
        return { axis, cssWidth: box.width, cssHeight: box.height, width: overlay.width, height: overlay.height };
      });
    })""")
    # two overlays per panel: the oblique cut and crosshair, then the scale bar and colorbar
    assert len(sizes) == 4
    for size in sizes:
        assert size["width"] == round(2 * size["cssWidth"]) and size["height"] == round(2 * size["cssHeight"]), size
    assert errors == [], errors
    context.close()


def test_align_fits_the_drift_alignment_py_fits(exported, drifting_volume, serve, open_page, hardware_adapter, browser_out):
    expected = estimate_global_slice_alignment(drifting_volume)
    page = open_page(f"{serve(browser_out)}/{exported}", webgpu=True)
    page.wait_for_selector(SLICE.format(axis=0), timeout=60_000)
    hardware_adapter(page.adapter())
    page.get_by_role("button", name="Advanced").click()
    page.get_by_label("Align slices with automatic global slice alignment").click()
    status = page.get_by_text(re.compile(r"^Aligned row"))
    status.wait_for(timeout=60_000)
    text = status.inner_text()
    page.screenshot(path=str(browser_out / "show3dslices_aligned.png"))
    assert text.endswith("(WebGPU)"), text
    # the 3D view's 8-bit copy of the volume is stated where the view is
    assert page.get_by_text("3D view samples an 8-bit copy; the slice panels show the float32 values.").is_visible()
    row, col = (float(value) for value in re.findall(r"[-+]\d+\.\d{3}", text))
    assert row == pytest.approx(expected["row_shift_px_per_slice"], abs=5e-4)
    assert col == pytest.approx(expected["col_shift_px_per_slice"], abs=5e-4)
    assert page.errors == [], page.errors


@pytest.fixture(scope="module")
def paged_aligned(drifting_volume, browser_out) -> str:
    """Two pages that drift opposite ways, saved with Align on: each page needs its own fit. Panels 350 px wide, as a
    report page that fits a 390 px phone sets them (the default 480 px is wider than that screen)."""
    from quantem.widget import Show3DSlices

    pages = np.stack([drifting_volume, drifting_volume[::-1]])
    Show3DSlices(pages, title="pages", page_labels=["forward", "back"], sampling=0.5, units="A", slice_alignment="auto",
                 panel_width_px=350).export_html(browser_out / "show3dslices_pages_aligned.html")
    return "show3dslices_pages_aligned.html"


def panel_pixels(page, axis: int) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(page.locator(SLICE.format(axis=axis)).screenshot())).convert("L"), dtype=np.int16)


def shown_shifts(page) -> tuple[float, float]:
    """The Row and Col shifts the Advanced controls show, px per slice."""
    labels = [page.locator(f'[aria-label^="{name} shift per slice"]').get_attribute("aria-label") for name in ("Row", "Column")]
    return tuple(float(re.search(r"(-?[\d.]+) px", label).group(1)) for label in labels)


def test_saved_alignment_opens_on_each_page_with_its_own_fit(paged_aligned, drifting_volume, serve, open_page, hardware_adapter, browser_out):
    # The panels drawn on open are those drawn after visiting the other page and coming back: before, the side panel
    # opened unaligned until a page switch, and once the GPU copy reached the screen the Top panel was blank. Each page
    # shows the fit of its own volume; before, every page used the first page's.
    fits = [estimate_global_slice_alignment(np.ascontiguousarray(volume)) for volume in (drifting_volume, drifting_volume[::-1])]
    page = open_page(f"{serve(browser_out)}/{paged_aligned}", webgpu=True)
    page.wait_for_selector(SLICE.format(axis=1), timeout=60_000)
    page.wait_for_timeout(4_000)
    hardware_adapter(page.adapter())
    assert panel_pixels(page, 0).mean() > 10, "the Top panel opened blank"
    page.get_by_role("button", name="Advanced").click()
    page.wait_for_timeout(500)
    side_on_open = panel_pixels(page, 1)
    slider = page.locator('input[aria-label="Show3DSlices page"]')
    for index, fit in enumerate(fits):
        if index:
            slider.focus()
            page.keyboard.press("ArrowRight")
            page.wait_for_timeout(1_500)
        assert shown_shifts(page) == (round(fit["row_shift_px_per_slice"], 3), round(fit["col_shift_px_per_slice"], 3)), index
    slider.focus()
    page.keyboard.press("Home")
    page.wait_for_timeout(1_500)
    side_back = panel_pixels(page, 1)
    page.screenshot(path=str(browser_out / "show3dslices_pages_aligned.png"))
    assert np.abs(side_on_open - side_back).mean() < 0.1
    assert page.errors == [], page.errors


OUTSIDE = """() => [...document.querySelectorAll('.MuiSlider-root, .MuiSwitch-root, button, .MuiSelect-select, .MuiToggleButtonGroup-root, .MuiTypography-root')]
  .map(el => [el, el.getBoundingClientRect()]).filter(([, box]) => box.width > 0 && (box.right > innerWidth + 0.5 || box.left < -0.5))
  .map(([el, box]) => `${(el.textContent || el.getAttribute('aria-label') || el.tagName).slice(0, 30)} ${Math.round(box.left)}-${Math.round(box.right)}`)"""


# Labels that sit on another line than the control after them: a wrapped row must keep each label with its control.
SPLIT = """() => [...document.querySelectorAll('p.MuiTypography-root')].map(label => {
  const control = label.nextElementSibling;
  if (!control || !(control.matches('.MuiSwitch-root, .MuiSlider-root') || control.querySelector('.MuiSwitch-root, .MuiSlider-root'))) return null;
  const [a, b] = [label.getBoundingClientRect(), control.getBoundingClientRect()];
  return a.width && b.width && Math.abs(a.top + a.bottom - b.top - b.bottom) / 2 > 10 ? label.textContent : null;
}).filter(Boolean)"""


def test_controls_stay_inside_a_390_px_phone(paged_aligned, chrome, serve, browser_out):
    # On one line, the Planes row (Vol Strength's slider) and the playback row (Bounce) ran past a 390 px screen;
    # wrapped, a row must not leave a label at the end of a line and its control on the next (Auto did).
    context = chrome.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
    page = context.new_page()
    page.goto(f"{serve(browser_out)}/{paged_aligned}")
    page.wait_for_selector(SLICE.format(axis=1), timeout=60_000)
    page.wait_for_timeout(3_000)
    page.get_by_role("button", name="Advanced").click()
    page.wait_for_timeout(500)
    page.screenshot(path=str(browser_out / "show3dslices_390.png"), full_page=True)
    assert page.evaluate(OUTSIDE) == []
    assert page.evaluate(SPLIT) == []
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    context.close()
