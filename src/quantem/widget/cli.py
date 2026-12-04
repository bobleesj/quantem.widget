"""``quantem`` command-line interface for the jobs that need no notebook.

    widget show2d a.dm4 b.tif c.npy --no-open          # images -> one shareable Show2D HTML page
    widget show2d ./survey/ --columns 4 --no-open      # a folder of images -> one gallery page
    widget show3d ./frames/ --no-open                  # a folder of frames -> one Show3D HTML page
    widget show3d stack.tif --encoding uint8 --no-open # one (frames, rows, cols) file -> Show3D HTML
    widget show3dslices volume.npy --sampling 15.12 0.178 0.178 --units A --no-open  # volume -> Show3DSlices
    widget show4dstem ./masters/                       # *_master.h5 -> live Show4DSTEM notebook
    widget show4dstem ./masters/ --backend webgpu --html   # HDF5-backed WebGPU browser folder
    widget show4dstem a_master.h5 b_master.h5 --html   # packed offline HTML per master
    widget build                                       # source checkout: build the widgets' JavaScript
    widget build --watch                               # rebuild each time a source file is saved
    widget update                                      # source checkouts: pull quantem.gpu and quantem.widget, build

``show4dstem`` orchestrates master discovery and loading (quantem.gpu when it
is installed, else the widget's dense reader), the ``Show4DSTEM`` widget and its
export helpers; WebGPU HTML keeps the compressed
HDF5 family on disk so Chrome range-fetches and decompresses chunks itself.
``show2d`` and ``show3d`` read image files through ``quantem.widget.io`` and
write the widget's own ``export_html`` page: the same file the toolbar Export
button saves, which opens offline, on phones and inside an ``<iframe>``.
``build`` is for an editable install of a source checkout, whose JavaScript is
not in the repository: it installs the Node packages once and runs the build.
``update`` brings the quantem.gpu and quantem.widget checkouts to their branches'
newest commits (fast-forward only) and builds.
"""
import argparse
import functools
import http.server
import importlib.util
import json
import os
import pathlib
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import webbrowser


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``quantem`` console script. Parse args, dispatch to a
    subcommand, return a process exit code."""
    parser = argparse.ArgumentParser(
        prog="widget",
        description=("Write images as a shareable Show2D or Show3D HTML page, open 4D-STEM masters in "
                     "Show4DSTEM, follow a folder of arriving scans, or build a source checkout."),
    )
    # A missing command is a usage error (exit 2), as for quantem-gpu.
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_show2d_args(subparsers.add_parser(
        "show2d", help="Write image file(s) or a folder of images as one Show2D HTML page."))
    _add_show3d_args(subparsers.add_parser(
        "show3d", help="Write a stack file, image files or a folder of frames as one Show3D HTML page."))
    _add_show3dslices_args(subparsers.add_parser(
        "show3dslices", help="Write one (slices, rows, cols) volume as a Show3DSlices HTML page (3D view, top and side)."))
    _add_show4dstem_args(subparsers.add_parser(
        "show4dstem",
        help="Render 4D-STEM master(s) as Show4DSTEM (live notebook, or --html)."))
    build = subparsers.add_parser(
        "build", help="Build the widgets' JavaScript in a source checkout (pip install -e); --watch rebuilds on save.")
    build.add_argument("--watch", action="store_true",
                       help="Keep running and rebuild each widget when one of its source files is saved.")
    subparsers.add_parser(
        "update", help="Pull the quantem.gpu and quantem.widget source checkouts (fast-forward only), then build.")
    live = subparsers.add_parser(
        "live", help="Open a Show4DSTEM notebook live on a folder: the newest scans show as they finish arriving.")
    live.add_argument("folder", help="Folder the detector writes its scans into.")
    live.add_argument("--latest", type=int, default=2, help="How many of the newest scans stay loaded (default 2).")
    live.add_argument("--pattern", default="*_master.h5",
                       help='Files to follow (default "*_master.h5"; "*.qem" for saved acquisitions).')
    live.add_argument("--save-dir", default=None, help="Folder the notebook is written into (default ~/Downloads).")
    live.add_argument("--no-open", action="store_true", help="Write the notebook but do not launch JupyterLab.")
    args = parser.parse_args(argv)
    # What a user can fix (a path, an argument, a missing package, too little memory) prints one
    # line and exits 1; anything else is a bug and keeps its traceback.
    try:
        if args.command == "show2d":
            return _show2d(args)
        if args.command == "show3d":
            return _show3d(args)
        if args.command == "show3dslices":
            return _show3dslices(args)
        if args.command == "build":
            return _build(args)
        if args.command == "update":
            return _update()
        if args.command == "live":
            return _live(args)
        return _show4dstem(args)
    except (OSError, ValueError, ImportError, MemoryError, NotImplementedError) as error:
        if isinstance(error, ImportError) and (error.name or "").startswith("quantem.widget"):
            raise  # a broken import inside this package, not a missing install
        print(f"widget: {' '.join(str(error).split()) or type(error).__name__}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
def _build(args: argparse.Namespace) -> int:
    """Build the widgets' JavaScript bundles in the source checkout this package is installed from.

    The bundles under ``static/`` are not in the repository, so an editable install shows no widget until
    they are built, and shows stale ones after a source edit. This runs ``npm ci`` when ``node_modules``
    is missing, then ``npm run build`` (with ``--watch``: until interrupted), from any working directory.
    Returns npm's exit code.
    """
    checkout = pathlib.Path(__file__).resolve().parents[3]
    if not (checkout / "package.json").is_file() or not (checkout / "scripts" / "build.mjs").is_file():
        raise ValueError(
            "this quantem.widget was installed from a wheel, which already holds its built JavaScript. "
            "To rebuild, clone the repository and install it with pip install -e.")
    npm = shutil.which("npm")
    if npm is None:
        raise OSError("npm was not found. Install Node.js 20 or newer (https://nodejs.org), open a new terminal "
                      "and run widget build again.")
    if not (checkout / "node_modules").is_dir():
        installed = subprocess.run([npm, "ci"], cwd=checkout).returncode
        if installed:
            return installed
    command = [npm, "run", "build", "--", "--watch"] if args.watch else [npm, "run", "build"]
    environment = dict(os.environ)
    gpu = importlib.util.find_spec("quantem.gpu")
    if gpu is not None and gpu.origin and "QUANTEM_GPU_SRC" not in environment and "PYTHON" not in environment:
        # the build reads quantem.gpu's kernels: point it at the installed checkout, wherever its folder is
        environment["QUANTEM_GPU_SRC"] = str(pathlib.Path(gpu.origin).resolve().parents[2])
    try:
        return subprocess.run(command, cwd=checkout, env=environment).returncode
    except KeyboardInterrupt:
        # Ctrl+C is how a watch ends
        return 0


def _update() -> int:
    """Bring the quantem.gpu and quantem.widget source checkouts to their branches' newest commits, then build.

    Each checkout stays on its branch and is only fast-forwarded: local commits or edits that block the pull stop
    the update with the checkout named, and nothing is merged, stashed or built. quantem.gpu is found from the
    installed package and skipped (with a line saying so) when it is not an editable checkout. A checkout whose
    ``pyproject.toml`` changed is installed again so new dependencies arrive. Works from any folder.
    """
    widget = pathlib.Path(__file__).resolve().parents[3]
    if not (widget / ".git").exists():
        raise ValueError(
            "this quantem.widget was installed from a wheel, not a source checkout. Update it with pip: "
            "pip install --upgrade quantem.widget")
    if shutil.which("git") is None:
        raise OSError("git was not found. Install Git, open a new terminal and run widget update again.")
    checkouts = [("quantem.widget", widget)]
    gpu = importlib.util.find_spec("quantem.gpu")
    gpu_checkout = pathlib.Path(gpu.origin).resolve().parents[3] if gpu is not None and gpu.origin else None
    if gpu_checkout is not None and (gpu_checkout / ".git").exists():
        # quantem.gpu first: the widget's build reads its kernels
        checkouts.insert(0, ("quantem.gpu", gpu_checkout))
    else:
        print("quantem.gpu: not a source checkout here, left as installed", flush=True)
    for name, checkout in checkouts:
        branch, before = _git(checkout, "rev-parse", "--abbrev-ref", "HEAD"), _git(checkout, "rev-parse", "--short", "HEAD")
        pyproject = (checkout / "pyproject.toml").read_bytes()
        pulled = subprocess.run(["git", "pull", "--ff-only", "--quiet"], cwd=checkout, capture_output=True, text=True)
        if pulled.returncode:
            raise ValueError(
                f"{name} ({checkout}, branch {branch}) could not be fast-forwarded: {pulled.stderr.strip()} "
                "Nothing was changed there and nothing was built.")
        after = _git(checkout, "rev-parse", "--short", "HEAD")
        # flushed so each line stays above the build output it precedes when the terminal is a pipe
        print(f"{name}: {branch} {before} -> {after}" if after != before else f"{name}: {branch} {before}, already newest",
              flush=True)
        if (checkout / "pyproject.toml").read_bytes() != pyproject:
            print(f"{name}: its dependencies changed, installing it again", flush=True)
            installed = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", str(checkout)]).returncode
            if installed:
                return installed
    built = _build(argparse.Namespace(watch=False))
    if not built:
        print("Updated. Restart the Jupyter kernel to use the new code.")
    return built


def _git(checkout: pathlib.Path, *arguments: str) -> str:
    """One line of ``git`` output from ``checkout`` (a commit, a branch name)."""
    return subprocess.run(["git", *arguments], cwd=checkout, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------------------
def _max_mb(value: str) -> float | None:
    """``--max-mb``: a size in MB, or ``none`` to write a page of any size (``max_mb=None`` in Python)."""
    if value.strip().lower() == "none":
        return None
    size = float(value)
    if size <= 0:
        raise argparse.ArgumentTypeError("--max-mb must be a positive size in MB, or none")
    return size


def _add_page_args(parser: argparse.ArgumentParser) -> None:
    """Options shared by ``show2d`` and ``show3d``, named as the widget keywords they set."""
    parser.add_argument("--save-dir", default=None, dest="save_dir", help="Output folder (default ~/Downloads).")
    parser.add_argument("--title", default=None,
                        help="Page and widget title; also names the file (default: the file or folder name).")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="One label per image (Show2D) or per frame (Show3D); default the file names.")
    parser.add_argument("--cmap", default=None, help="Colormap, e.g. inferno, gray, viridis.")
    parser.add_argument("--vmin", type=float, default=None, help="Display contrast floor, in image units.")
    parser.add_argument("--vmax", type=float, default=None, help="Display contrast ceiling, in image units.")
    parser.add_argument("--sampling", type=float, default=None,
                        help="Pixel size in --units; overrides the calibration a DM or EMD file carries.")
    parser.add_argument("--units", default=None, help="Unit of --sampling, e.g. nm or A.")
    parser.add_argument("--link-contrast", action=argparse.BooleanOptionalAction, default=None, dest="link_contrast",
                        help=("Share one contrast range across panels (Show2D default) or give each panel its own; "
                              "use --no-link-contrast for images on different value scales."))
    parser.add_argument("--columns", type=int, default=None, help="Panels across the gallery.")
    parser.add_argument("--size", default="medium", choices=("small", "medium", "large", "xlarge"),
                        help="Width of each panel: 300, 450, 600 or 900 CSS px (default medium).")
    parser.add_argument("--encoding", default="full", choices=("full", "uint8"),
                        help="full keeps exact float32 pixels (default); uint8 packs each panel over its own range.")
    parser.add_argument("--image-bin", type=int, default=None, dest="image_bin", choices=(1, 2, 4, 8),
                        help="Mean-bin the embedded pixels by this factor (needs --encoding uint8). Default 1.")
    parser.add_argument("--max-mb", type=_max_mb, default=80.0, dest="max_mb",
                        help="Refuse a page estimated above this size in MB (default 80); none writes any size.")
    parser.add_argument("--no-open", action="store_true", help="Write the page but do not open a browser.")
    parser.add_argument("--serve", action="store_true",
                        help="Open the page from a local HTTP server instead of file:// (a tunnelable URL).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print the widget's loading messages.")


def _add_show2d_args(parser: argparse.ArgumentParser) -> None:
    """Arguments of ``widget show2d``: image files, or one folder, to a Show2D page."""
    parser.add_argument("path", nargs="+",
                        help="Image files (.dm3/.dm4, .emd, .tif, .png, .jpg, .npy), or one folder of them.")
    parser.add_argument("--pattern", default="*", help="Folder input: glob selecting the images (default *).")
    _add_page_args(parser)
    parser.add_argument("--log-scale", action="store_true", dest="log_scale", help="Show log(1 + value).")


def _add_show3d_args(parser: argparse.ArgumentParser) -> None:
    """Arguments of ``widget show3d``: a stack file, 2D frame files or one folder of frames, to a Show3D page."""
    parser.add_argument("path", nargs="+",
                        help=("One (frames, rows, cols) .npy or .tif stack, several stacks (one panel each), "
                              "several 2D image files (one frame each), or one folder of frames."))
    parser.add_argument("--pattern", default="*", help="Folder input: glob selecting the frames (default *).")
    _add_page_args(parser)
    parser.add_argument("--fps", type=float, default=None, help="Playback rate in frames per second (default 30).")


def _input_paths(paths: list[str], pattern: str) -> tuple[str, list[pathlib.Path]]:
    """``(default title, image files)``: files as given, or one folder's images matching ``pattern`` in natural order."""
    from quantem.widget.io.image import _IMAGE_SUFFIXES, _natural_key

    resolved = [pathlib.Path(path).expanduser() for path in paths]
    for path in resolved:
        if not path.exists():
            raise FileNotFoundError(f"not found: {path}")
    folders = [path for path in resolved if path.is_dir()]
    if not folders:
        return (resolved[0].stem if len(resolved) == 1 else ""), resolved
    if len(resolved) > 1:
        raise ValueError("pass one folder, or image files, not both and not several folders")
    folder = folders[0]
    files = sorted((path for path in folder.glob(pattern)
                    if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES and not path.name.startswith(".")),
                   key=_natural_key)
    if not files:
        raise FileNotFoundError(f"no readable images in {folder} matching {pattern!r}")
    return folder.name, files


def _widget_options(args: argparse.Namespace) -> dict:
    """The widget keywords the shared flags set; a flag left out keeps the widget's own default."""
    options = {"size": args.size, "verbose": args.verbose}
    for name in ("title", "cmap", "vmin", "vmax", "sampling", "units", "columns", "link_contrast"):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    return options


def _check_labels(labels: list[str] | None, count: int, what: str) -> None:
    """``--labels`` must name every image or frame; a short or long list is refused, never padded or cut."""
    if labels is not None and len(labels) != count:
        raise ValueError(f"--labels gives {len(labels)} for {count} {what}{'' if count == 1 else 's'}; give one per {what}")


def _calibration(dataset) -> dict:
    """``sampling`` / ``units`` from a calibrated reader result (DM, EMD); none for a plain pixel grid."""
    units = tuple(getattr(dataset, "units", ()) or ())
    if not units or all(str(unit) in ("pixels", "px", "") for unit in units):
        return {}
    return {"sampling": float(dataset.sampling[-1]), "units": str(units[-1])}


def _write_page(widget, args: argparse.Namespace) -> int:
    """Write the widget's ``export_html`` page into ``--save-dir`` under its default name, report it, open it."""
    if (args.image_bin or 1) > 1 and args.encoding == "full":
        raise ValueError("--image-bin needs --encoding uint8; the full encoding keeps every native pixel")
    out_dir = _out_dir(args.save_dir)
    options = widget._html_export_choice(args.encoding, args.image_bin)
    if args.max_mb is not None:
        # the size check of export_html, worded with the flags that answer it
        estimate_mb = widget._estimate_html_export_mb(**options)
        if estimate_mb > args.max_mb:
            uint8_mb = widget._estimate_html_export_mb(quantized=True, image_bin=options["image_bin"])
            raise ValueError(
                f"the page would embed about {estimate_mb:.0f} MB, above --max-mb {args.max_mb:g} (a large "
                f"single file often fails to open from disk); use --encoding uint8 (about {uint8_mb:.0f} MB), "
                f"add --image-bin 2 or 4 with uint8, or pass --max-mb {estimate_mb:.0f} to write it anyway")
    path = out_dir / widget._default_html_export_path(**options).name
    widget.export_html(path, title=args.title, encoding=args.encoding, image_bin=args.image_bin, max_mb=None)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"wrote {path} ({size_mb:.1f} MB, {widget._export_mode_label(**options)})", flush=True)
    if not args.no_open:
        _open_html(path, serve=args.serve, no_open=False)
    return 0


def _show2d(args: argparse.Namespace) -> int:
    """``widget show2d``: every image becomes one panel of a Show2D page."""
    from quantem.widget import Show2D, io

    title, files = _input_paths(args.path, args.pattern)
    options = _widget_options(args)
    options.setdefault("title", title or "Show2D")
    if args.log_scale:
        options["log_scale"] = True
    _check_labels(args.labels, len(files), "image")
    widget = Show2D([io.read_image(path) for path in files], labels=args.labels or [path.stem for path in files], **options)
    try:
        return _write_page(widget, args)
    finally:
        widget.close()


def _read_stack_file(path: pathlib.Path):
    """Every frame of one file: the whole array of a .npy or .tif, else the reader's single image."""
    import numpy as np

    from quantem.widget import io

    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    if suffix in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(path)
    return io.read_image(path)


def _show3d(args: argparse.Namespace) -> int:
    """``widget show3d``: one stack per panel, or 2D files and folder frames played in order."""
    import numpy as np

    from quantem.widget import Show3D

    title, files = _input_paths(args.path, args.pattern)
    options = _widget_options(args)
    if args.fps is not None:
        options["fps"] = args.fps

    items = [_read_stack_file(path) for path in files]
    arrays = [np.asarray(getattr(item, "array", item)) for item in items]
    is_image = [array.ndim == 2 or (array.ndim == 3 and array.shape[-1] == 3 and hasattr(items[i], "array"))
                for i, array in enumerate(arrays)]
    options.setdefault("title", title or "Show3D")
    if "sampling" not in options:
        options.update(_calibration(items[0]))
    if all(is_image):
        if len(arrays) < 2:
            raise ValueError(f"{files[0].name} is one 2D image; Show3D needs a stack file, several images or a folder")
        shapes = {array.shape for array in arrays}
        if len(shapes) > 1:
            raise ValueError(f"frames differ in shape {sorted(shapes)}; Show3D plays frames of one shape")
        _check_labels(args.labels, len(files), "frame")
        widget = Show3D(np.stack(arrays), labels=args.labels or [path.stem for path in files], **options)
    elif not any(is_image):
        if args.labels is not None:
            _check_labels(args.labels, int(arrays[0].shape[0]), "frame")
        panel_titles = [path.stem for path in files] if len(files) > 1 else None
        widget = Show3D(*arrays, labels=args.labels, panel_titles=panel_titles, **options)
    else:
        raise ValueError("mix of 2D images and stacks; pass only stacks (one panel each) or only 2D frames")
    try:
        return _write_page(widget, args)
    finally:
        widget.close()


def _add_show3dslices_args(parser: argparse.ArgumentParser) -> None:
    """Arguments of ``widget show3dslices``, named as the Show3DSlices keywords they set."""
    parser.add_argument("path", help="One (slices, rows, cols) .npy or .tif volume; slice 0 is the beam entrance.")
    parser.add_argument("--save-dir", default=None, dest="save_dir", help="Output folder (default ~/Downloads).")
    parser.add_argument("--title", default=None, help="Page and widget title; also names the file (default: the file name).")
    parser.add_argument("--cmap", default="gray", help="Colormap (default gray).")
    parser.add_argument("--vmin", type=float, default=None, help="Display contrast floor, in volume units.")
    parser.add_argument("--vmax", type=float, default=None, help="Display contrast ceiling, in volume units.")
    parser.add_argument("--sampling", type=float, nargs="+", default=None,
                        help="Voxel size in --units: one value for every axis, or three for (slice, row, col).")
    parser.add_argument("--units", default=None, help="Unit of --sampling, A or nm (default A).")
    parser.add_argument("--slice-stretch", type=float, default=10.0, dest="slice_stretch",
                        help="Display stretch of the depth axis, 1 to 50 (default 10).")
    parser.add_argument("--view", default="tilted", choices=("tilted", "top", "side"),
                        help="Opening camera of the 3D view: tilted (default, depth columns upright), top or side.")
    parser.add_argument("--volume-opacity", type=float, default=0.6, dest="volume_opacity",
                        help="Vol Strength of the 3D view, 0 to 1 (default 0.6).")
    parser.add_argument("--slice-plane-opacity", type=float, default=0.25, dest="slice_plane_opacity",
                        help="Opacity of the slice planes in the 3D view, 0 to 1 (default 0.25).")
    parser.add_argument("--orthographic", action="store_true", help="Orthographic 3D projection (default perspective).")
    parser.add_argument("--encoding", default="full", choices=("full", "uint8"),
                        help="full keeps exact float32 voxels (default); uint8 packs the volume over its own range.")
    parser.add_argument("--no-open", action="store_true", help="Write the page but do not open a browser.")
    parser.add_argument("--serve", action="store_true",
                        help="Open the page from a local HTTP server instead of file:// (a tunnelable URL).")


def _show3dslices(args: argparse.Namespace) -> int:
    """``widget show3dslices``: one volume file to a Show3DSlices page."""
    import numpy as np

    from quantem.widget import Show3DSlices

    path = pathlib.Path(args.path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"not found: {path}")
    item = _read_stack_file(path)
    volume = np.asarray(getattr(item, "array", item))
    if volume.ndim != 3:
        raise ValueError(f"{path.name} has shape {volume.shape}; Show3DSlices takes one (slices, rows, cols) volume")
    if args.sampling is not None and len(args.sampling) not in (1, 3):
        raise ValueError(f"--sampling takes one value or three (slice, row, col), got {len(args.sampling)}")
    sampling = None if args.sampling is None else (args.sampling[0] if len(args.sampling) == 1 else tuple(args.sampling))
    widget = Show3DSlices(volume, title=args.title or path.stem, cmap=args.cmap, vmin=args.vmin, vmax=args.vmax,
                          sampling=sampling, units=args.units, slice_stretch=args.slice_stretch, view=args.view,
                          volume_opacity=args.volume_opacity, slice_plane_opacity=args.slice_plane_opacity,
                          orthographic=args.orthographic)
    try:
        out = _out_dir(args.save_dir) / widget._default_html_export_path(quantized=args.encoding == "uint8").name
        widget.export_html(out, title=args.title, encoding=args.encoding)
        print(f"wrote {out} ({out.stat().st_size / (1024 * 1024):.1f} MB, {args.encoding})", flush=True)
        if not args.no_open:
            _open_html(out, serve=args.serve, no_open=False)
        return 0
    finally:
        widget.close()


# ---------------------------------------------------------------------------
def _add_show4dstem_args(parser: argparse.ArgumentParser) -> None:
    """Attach the ``show4dstem`` options."""

    parser.add_argument("path", nargs="+",
                        help="A 4D-STEM master, a folder of masters, or several master files.")
    parser.add_argument("--save-dir", default=None, help="Output folder (default ~/Downloads).")
    parser.add_argument("--no-open", action="store_true", help="Write the file(s) but do not launch anything.")
    parser.add_argument("--serve", action="store_true",
                        help="Open via a local HTTP server even for self-contained files (tunnelable URL).")
    parser.add_argument("--title", default=None, help="Viewer page title.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose progress.")
    parser.add_argument("--detector-bin", type=int, default=None,
                        help=(
                            "--html: detector binning factor (mean of each block). "
                            "Default 1, full detector sampling."
                        ))
    parser.add_argument("--max-gb", type=float, default=None, dest="max_gb",
                        help=("Largest dense array to read when quantem.gpu or a GPU is missing, in GB. "
                              "Default: 80%% of the available memory. Nothing is binned or cropped to fit."))
    parser.add_argument("--count", type=int, default=None,
                        help="Require and load this many compatible masters from the input.")
    parser.add_argument("--html", action="store_true",
                        help="Export a standalone offline-WebGPU HTML instead of a live notebook.")
    parser.add_argument("--dtype", default="auto", choices=("auto", "uint8", "uint16"),
                        help=("--html: packed dtype of the exported counts: auto (default; uint8 when every "
                              "count fits, else uint16, so nothing clips), uint8 or uint16."))
    parser.add_argument("--backend", default="auto", choices=("auto", "webgpu"),
                        help=("auto (default): the data loads onto CUDA, Apple MPS or the CPU, whichever "
                              "this machine has; webgpu (with --html): the browser reads the HDF5 files."))


def _show4dstem(args: argparse.Namespace) -> int:
    """Resolve the master(s), render Show4DSTEM, open the result.

    4D-STEM renders to a live Jupyter notebook by default (full real-time WebGPU, no
    large file); ``--html`` instead exports the self-contained offline-WebGPU HTML.
    One path can be a master file or a folder; several paths are taken as a list of
    masters and become one comparison viewer (the multi-tilt case)."""
    if args.serve and not args.html:
        raise ValueError("--serve opens an --html export over HTTP; add --html.")
    paths = [pathlib.Path(raw).expanduser().resolve() for raw in args.path]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("path does not exist: " + ", ".join(missing))
    if args.html and all(path.suffix.lower() == ".qem" for path in paths):
        # Encoded acquisitions reach the browser only as a WebGPU folder that streams them.
        from quantem.widget.show4dstem.export import write_qem_bundle

        label = paths[0].stem if len(paths) == 1 else f"{len(paths)}_datasets"
        out_dir = _out_dir(args.save_dir) / f"{label}_show4dstem_webgpu"
        _prepare_show4dstem_webgpu_output_dir(out_dir)
        launcher = write_qem_bundle(paths, out_dir, title=args.title or label)
        print(f"{len(paths)} .qem file(s), backend webgpu -> {out_dir}")
        _open_show4dstem_command(launcher, no_open=args.no_open)
        return 0
    if len(paths) > 1:
        masters = _select_show4dstem_masters([str(path) for path in paths], args)
        return _do_4dstem(masters, f"{len(masters)}_datasets", args)
    path = paths[0]
    from quantem.widget.adapters import gpu as gpu_adapter
    from quantem.widget.show4dstem.reader import find_masters

    discover = gpu_adapter.discover_masters if gpu_adapter.available() else find_masters
    masters = [str(path)] if path.is_file() else discover(path)
    masters = [
        master
        for master in masters
        if not _is_show4dstem_generated_master_link(pathlib.Path(master))
    ]
    if not masters:
        raise ValueError(f"no *_master.h5 found in {path}")
    masters = _select_show4dstem_masters(masters, args)
    label = pathlib.Path(masters[0]).stem.replace("_master", "") if path.is_file() else path.name
    return _do_4dstem(masters, label, args)


def _do_4dstem(masters: list[str], label: str, args: argparse.Namespace) -> int:
    """Dispatch 4D-STEM master(s) to either a live notebook (default) or an offline
    HTML (``--html``), then launch/open it. One master opens alone; many open as a
    dataset comparison (the multi-tilt case)."""
    args.detector_bin = _effective_detector_bin(args)
    if args.html:
        if args.backend == "webgpu":
            output = _render_4dstem_webgpu_h5(masters, label, args)
            _open_show4dstem_command(output.parent / "Show4DSTEM.command", no_open=args.no_open)
            return 0
        outputs = _render_4dstem(masters, args)
        if len(outputs) > 1:
            print(f"wrote {len(outputs)} HTML files to {outputs[0].parent}")
        _open_html(outputs[0], serve=args.serve, no_open=args.no_open)
        return 0
    if args.backend == "webgpu":
        raise ValueError("Show4DSTEM --backend webgpu writes browser HTML; add --html.")
    notebook = _render_4dstem_notebook(masters, label, args)
    _launch_notebook(notebook, no_open=args.no_open)
    return 0


def _select_show4dstem_masters(masters: list[str], args: argparse.Namespace) -> list[str]:
    """Apply Show4DSTEM ``--count`` as an exact compatible-master request."""

    count = args.count
    if count is None:
        return list(masters)
    count = int(count)
    if count < 1:
        raise ValueError(f"--count must be a positive integer, got {count}")
    if len(masters) < count:
        raise ValueError(
            f"--count {count} requested but only {len(masters)} master(s) were found."
        )
    return list(masters[:count])


def _is_show4dstem_generated_master_link(path: pathlib.Path) -> bool:
    """Return whether *path* is a link created by a CLI WebGPU export.

    Rerunning ``widget show4dstem <source-folder> --save-dir <source-folder>``
    must select the original masters, not the anonymous ``dataset_XX``
    links placed in its owned ``*_show4dstem_webgpu`` output folder (in its
    ``data`` folder). A link there may be a hardlink or copy on Windows, so
    the folder decides, not the kind of file.
    """
    return any(parent.name.endswith("_show4dstem_webgpu") for parent in path.parents[:2])


_TILT_COORDINATE_RE = re.compile(
    r"_(?P<x>[+-]?\d+(?:\.\d+)?)x_(?P<y>[+-]?\d+(?:\.\d+)?)y_"
)


def _show4dstem_dataset_label(master: str, index: int) -> str:
    """Return a useful dataset label, including coordinates when available."""
    match = _TILT_COORDINATE_RE.search(pathlib.Path(master).name)
    if match is None:
        return f"Dataset {index + 1}"

    def format_coordinate(value: str) -> str:
        """Signed, at most two decimals, always one: ``+1.0``, ``-0.25``."""
        text = f"{float(value):+.2f}".rstrip("0").rstrip(".")
        return text if "." in text else f"{text}.0"

    return f"Tilt ({format_coordinate(match['x'])}, {format_coordinate(match['y'])})"


def _effective_detector_bin(args: argparse.Namespace) -> int:
    """``--detector-bin`` (argparse already made it an int), 1 when omitted; zero or negative is refused."""
    detector_bin = 1 if args.detector_bin is None else args.detector_bin
    if detector_bin < 1:
        raise ValueError(f"--detector-bin must be a positive integer, got {detector_bin}")
    return detector_bin


def _render_4dstem_notebook(masters: list[str], label: str, args: argparse.Namespace) -> pathlib.Path:
    """Write a live Jupyter notebook that loads the 4D-STEM master(s) and opens a
    kernel-backed ``Show4DSTEM`` (no baked HTML). Each master stays encoded on the
    GPU at full detector sampling; many open as a dataset comparison (the
    multi-tilt case). The notebook is the editable, real-use surface; ``--html`` is
    the share artifact."""
    if int(args.detector_bin) != 1:
        raise ValueError(
            "A live Show4DSTEM notebook keeps full detector sampling in encoded GPU "
            "storage; --detector-bin applies to --html exports only."
        )
    print(f"{len(masters)} master(s) -> Show4DSTEM (live notebook)")
    if len(masters) == 1:
        # a path opens through quantem.gpu when it is installed, else densely
        source = (
            "from quantem.widget import Show4DSTEM\n"
            "\n"
            f"Show4DSTEM({masters[0]!r})\n"
        )
    else:
        # one Dataset4dstem per master on a GPU, one quantem core Dataset4dstem each elsewhere
        source = (
            "from quantem.widget import Show4DSTEM, read_4dstem\n"
            "\n"
            f"masters = {masters!r}\n"
            "data = read_4dstem(masters)\n"
            "Show4DSTEM(data)\n"
        )
    title = [f"# {label}\n", f"\n{len(masters)} master(s), full detector sampling."]
    return _write_viewer_notebook(_out_dir(args.save_dir) / f"{label}.ipynb", title, "viewer", source)


def _live(args: argparse.Namespace) -> int:
    """Write and open a notebook whose one cell shows ``folder`` live with ``Show4DSTEM.live``."""
    folder = pathlib.Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder to show live")
    if args.latest < 1:
        raise ValueError("--latest is how many of the newest scans stay loaded: 1 or more")
    pattern = "" if args.pattern == "*_master.h5" else f", pattern={args.pattern!r}"
    source = (
        "from quantem.widget import Show4DSTEM\n"
        "\n"
        f"viewer = Show4DSTEM.live({str(folder)!r}, latest={args.latest}{pattern})\n"
        "viewer\n"
    )
    title = [f"# Live: {folder.name}\n",
             f"\nThe newest {args.latest} scan(s) under `{folder}` load as they finish arriving. "
             "`viewer.close()` stops it and frees them."]
    notebook = _write_viewer_notebook(_out_dir(args.save_dir) / f"live_{folder.name}.ipynb", title, "viewer", source)
    _launch_notebook(notebook, no_open=args.no_open)
    return 0


def _write_viewer_notebook(path: pathlib.Path, title: list[str], cell_id: str, source: str) -> pathlib.Path:
    """Write a two-cell notebook, a markdown ``title`` and one code cell that opens the viewer, to ``path``."""
    nb = {
        "cells": [
            {"cell_type": "markdown", "id": "title", "metadata": {}, "source": title},
            {
                "cell_type": "code",
                "id": cell_id,
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source.splitlines(keepends=True),
            },
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb, indent=1))
    return path


def _launch_notebook(notebook: pathlib.Path, *, no_open: bool) -> None:
    """Open the notebook for the user. Locally (a Mac or any box with a display) start
    ``jupyter lab`` on it, which opens the browser. On a headless/remote box a browser
    cannot be reached, so print the path plus the ``mj jupyter`` hint instead (never
    start a server the user cannot see)."""
    headless = sys.platform != "darwin" and not os.environ.get("DISPLAY")
    if no_open or headless:
        print(f"wrote {notebook}")
        if headless:
            print(f"  open it with:  jupyter lab {notebook}")
        return
    jupyter = shutil.which("jupyter")
    if jupyter is None:
        probe = subprocess.run(
            [sys.executable, "-m", "jupyter", "lab", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        command = [sys.executable, "-m", "jupyter", "lab", str(notebook)] if probe.returncode == 0 else None
    else:
        command = [jupyter, "lab", str(notebook)]
    if command is None:
        print(f"wrote {notebook}")
        print("  jupyter not found in this Python; install it or open the notebook in your editor")
        return
    print(f"launching jupyter lab on {notebook}")
    subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _open_show4dstem_command(command: pathlib.Path, *, no_open: bool) -> None:
    """Open a generated Show4DSTEM WebGPU folder.

    The ``.command`` launcher is a macOS script, so macOS opens it; elsewhere the
    folder's stdlib Range server is printed as one command, with the page to
    open in Chrome (WebGPU needs a Chromium browser).
    """
    if sys.platform != "darwin":
        root, port = command.parent.resolve(), _free_port(8794)
        print(f"serve it, then open http://127.0.0.1:{port}/ in Chrome:\n"
              f"  python3 {root / '.viewer' / 'serve_range.py'} --root {root} --port {port}")
        return
    if no_open or not command.is_file():
        print(f"wrote {command}")
        return
    subprocess.Popen(["open", str(command)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"opened {command}")


def _free_port(start: int) -> int:
    """First loopback port from ``start`` that nothing listens on, as the macOS launcher advances."""
    import socket

    for port in range(start, start + 100):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def _render_4dstem_webgpu_h5(
    masters: list[str],
    label: str,
    args: argparse.Namespace,
) -> pathlib.Path:
    """Render Show4DSTEM WebGPU HTML over linked H5 data."""

    from quantem.widget import Show4DSTEM
    from quantem.widget.show4dstem.export import bundle_master_urls, write_webgpu_bundle
    from quantem.widget.show4dstem.widget import master_contract

    if int(args.detector_bin) != 1:
        raise ValueError(
            "Show4DSTEM --backend webgpu uses linked HDF5 files with browser "
            "range reads; keep --detector-bin 1."
        )
    contracts = [master_contract(master) for master in masters]
    first = contracts[0]
    scan_shape = first.get("scan_shape")
    detector_shape = first.get("detector_shape")
    n_frames = first.get("n_frames")
    if scan_shape is None or detector_shape is None or n_frames is None:
        raise ValueError("could not infer scan/detector shape from the first master")
    expected = {
        "scan_shape": tuple(int(value) for value in scan_shape),
        "detector_shape": tuple(int(value) for value in detector_shape),
        "n_frames": int(n_frames),
    }
    for master, contract in zip(masters[1:], contracts[1:], strict=True):
        observed = {
            "scan_shape": tuple(int(value) for value in contract.get("scan_shape") or ()),
            "detector_shape": tuple(int(value) for value in contract.get("detector_shape") or ()),
            "n_frames": int(contract.get("n_frames") or 0),
        }
        if observed != expected:
            raise ValueError(
                f"incompatible Show4DSTEM master {pathlib.Path(master).name!r}: "
                f"{observed}; expected {expected}"
            )

    out_dir = _out_dir(args.save_dir) / f"{label}_show4dstem_webgpu"
    replaced = _prepare_show4dstem_webgpu_output_dir(out_dir)
    if replaced:
        print(f"replaced existing Show4DSTEM WebGPU export: {out_dir}")
    link_labels = [f"dataset_{idx:02d}" for idx in range(len(masters))]
    frame_labels = [_show4dstem_dataset_label(master, idx) for idx, master in enumerate(masters)]
    data_dir = out_dir / "data"
    data_dir.mkdir()
    for master, dataset_label in zip(masters, link_labels, strict=True):
        _link_show4dstem_h5_family(data_dir, pathlib.Path(master), dataset_label)

    widget = Show4DSTEM(
        None,
        h5_urls=bundle_master_urls(data_dir, viewer_prefix="../data"),
        scan_shape=expected["scan_shape"],
        detector_shape=expected["detector_shape"],
        frame_dim_label="Dataset",
        frame_labels=frame_labels,
        view_mode="multiple" if len(masters) > 1 else "single",
        compare_max_panels=max(1, len(masters)),
        compare_group_mode="all",
        compare_dp_mode="selected" if len(masters) > 1 else "average",
        title=args.title or label,
        verbose=bool(args.verbose),
        show_controls=True,
    )
    # the browser decodes the HDF5 counts itself, so "auto" keeps the lossless uint16
    write_webgpu_bundle(widget, out_dir, title=args.title or label,
                        h5_decode_dtype="uint16" if args.dtype == "auto" else args.dtype)
    out = out_dir / "index.html"
    print(f"{len(masters)} master(s), backend webgpu, bin 1, dtype {args.dtype} -> {out_dir}")
    return out


def _prepare_show4dstem_webgpu_output_dir(out_dir: pathlib.Path) -> bool:
    """Create a fresh generated Show4DSTEM WebGPU export directory.

    The CLI owns ``*_show4dstem_webgpu`` directories. Reusing one is unsafe:
    stale ``index.html`` files, lazy metadata, or generated shards can make a
    launcher open yesterday's viewer while appearing to run today's command.
    """

    if not out_dir.name.endswith("_show4dstem_webgpu"):
        raise ValueError(
            "internal error: refusing to replace a non-Show4DSTEM WebGPU "
            f"output directory: {out_dir}"
        )
    existed = out_dir.exists() or out_dir.is_symlink()
    if out_dir.is_symlink() or out_dir.is_file():
        out_dir.unlink()
    elif out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    return existed


def _link_show4dstem_h5_family(out_dir: pathlib.Path, master: pathlib.Path, label: str) -> None:
    """Symlink a master and same-prefix data chunks under an anonymous label."""
    from quantem.widget.io.links import replace_link

    source_master = master.expanduser().resolve()
    source_prefix = source_master.name[: -len("_master.h5")]
    master_link = out_dir / f"{label}_master.h5"
    replace_link(master_link, source_master)
    for data_file in sorted(source_master.parent.glob(f"{source_prefix}_data_*.h5")):
        data_link = out_dir / data_file.name.replace(source_prefix, label, 1)
        replace_link(data_link, data_file.resolve())


def _lossless_pack_dtype(counts, stem: str) -> str:
    """uint8 when every count fits 0..255, else uint16, saying so when the wider type is needed."""
    largest = float(counts.max())
    if largest <= 255:
        return "uint8"
    print(f"{stem}: counts reach {largest:.0f}, packed as uint16 (uint8 holds 0..255)")
    return "uint16"


def _check_html_payload(master: str, detector_bin: int, dtype: str) -> None:
    """Refuse a master whose packed counts cannot fit one offline page, before reading it."""
    from quantem.widget.show4dstem.export import check_html_payload
    from quantem.widget.show4dstem.reader import master_layout

    layout = master_layout(master)
    if layout is not None:
        frames, det_shape, _ = layout
        check_html_payload(frames, (1, 1), det_shape, dtype, detector_bin, 1, cli=True)


def _master_to_binned_numpy(master: str, detector_bin: int, max_bytes: int | None = None):
    """Return one master as float32 ``(scan_row, scan_col, det_row, det_col)``.

    ``detector_bin > 1`` replaces each ``detector_bin`` x ``detector_bin`` detector block by its
    mean (exact integer sum, one division), rounded to the nearest count: an offline
    HTML embeds the whole array, and the mean stays in the raw count range so
    uint8/uint16 packing never clips. The acquisition stays encoded on the GPU and
    is read about 256 MiB of scan rows at a time, so the dense cube (19 GB for
    512 x 512 x 192 x 192 uint16) never exists.
    """
    from quantem.widget.adapters import gpu as gpu_adapter
    from quantem.widget.show4dstem.reader import read_dense

    if gpu_adapter.accelerator_ready():
        with gpu_adapter.load_acquisition(master) as acquisition:
            cols = acquisition.shape[1]
            return _bin_scan_rows(
                acquisition.shape, lambda start, stop: acquisition.read(scan_region=(start, stop, 0, cols)), detector_bin)
    # no quantem.gpu or no GPU: read the master densely on the host, then bin it in the same
    # scan-row blocks, since the exact int64 block sum of the whole cube would need 4x its size
    values_t = read_dense(master, "cpu", max_bytes=max_bytes, verbose=False)
    return _bin_scan_rows(values_t.shape, lambda start, stop: values_t[start:stop], detector_bin)


def _bin_scan_rows(shape, read_rows, detector_bin: int):
    """Detector-bin a ``(rows, cols, det_rows, det_cols)`` source about 256 MiB of scan rows at a time.

    ``read_rows(start, stop)`` returns the counts of scan rows ``start:stop``; each block is
    mean-binned (``detector_bin_mean``) and rounded to the nearest count when ``detector_bin > 1``,
    so the transient memory is one block, not the whole cube.
    """
    import numpy as np

    from quantem.widget.counts import CHUNK_BYTES, detector_bin_mean

    rows, cols, det_rows, det_cols = shape
    if det_rows % detector_bin or det_cols % detector_bin:
        raise ValueError(
            f"--detector-bin {detector_bin} does not divide the {det_rows} x {det_cols} detector; "
            "choose a factor of both sides."
        )
    binned = np.empty((rows, cols, det_rows // detector_bin, det_cols // detector_bin), np.float32)
    block_rows = max(1, CHUNK_BYTES // (cols * det_rows * det_cols * 4))
    for row in range(0, rows, block_rows):
        stop = min(rows, row + block_rows)
        block = detector_bin_mean(read_rows(row, stop), detector_bin)
        binned[row:stop] = np.round(block) if detector_bin > 1 else block
    return binned


def _render_4dstem(masters: list[str], args: argparse.Namespace) -> list[pathlib.Path]:
    """Render each 4D-STEM master as one offline WebGPU Show4DSTEM HTML.

    Each master is loaded with the requested detector binning (``--detector-bin``, default
    1 for full detector sampling) and packed into its own page."""
    from quantem.widget import Show4DSTEM
    from quantem.widget.adapters import gpu as gpu_adapter
    out_dir = _out_dir(args.save_dir)
    export_dtype = args.dtype  # "auto" resolves per master once its counts are known (_lossless_pack_dtype)
    outputs = []
    iterator = masters
    if args.verbose:
        try:
            from tqdm import tqdm
            iterator = tqdm(masters, desc="export")
        except ImportError:
            pass
    for master in iterator:
        stem = pathlib.Path(master).stem.replace("_master", "")
        try:
            # Mean-bin at load (memory-safe: the full 19 GB stack never materializes), so the
            # export does no further binning. "auto" packs at least one byte per count, so the
            # uint8 size is the bound to check before reading.
            _check_html_payload(master, args.detector_bin, "uint8" if export_dtype == "auto" else export_dtype)
            binned = _master_to_binned_numpy(
                master, args.detector_bin, None if args.max_gb is None else int(args.max_gb * 1e9))
            if args.detector_bin > 1:
                # no silent reduction: name the factor and how to keep the full detector
                det_rows, det_cols = binned.shape[2:]
                print(f"{stem}: detector binned {args.detector_bin}x{args.detector_bin} (mean of each block), "
                      f"{det_rows * args.detector_bin}x{det_cols * args.detector_bin} -> {det_rows}x{det_cols}; "
                      "pass --detector-bin 1 for the full detector")
            pack_dtype = _lossless_pack_dtype(binned, stem) if export_dtype == "auto" else export_dtype
            # the page carries the calibration the file's header records, with the detector step grown by the binning
            calibration = gpu_adapter.header_calibration(gpu_adapter.inspect_master(master).metadata) if gpu_adapter.available() else {}
            for name in ("detector_sampling_mrad", "detector_sampling_inv_A"):
                if calibration.get(name) is not None:
                    calibration[name] = [step * args.detector_bin for step in calibration[name]]
            widget = Show4DSTEM(binned, **calibration)
            out = out_dir / f"{stem}.html"
            widget.export_html(str(out), title=args.title or stem, dtype=pack_dtype)
            outputs.append(out)
        except (RuntimeError, ValueError, OSError, MemoryError) as error:
            print(f"widget: skipped {stem}: {error}", file=sys.stderr)
    if not outputs:
        raise ValueError("every master failed to export (see messages above)")
    return outputs


# ---------------------------------------------------------------------------
def _out_dir(out: str | None) -> pathlib.Path:
    """Resolve the output directory (``--save-dir`` or the default ``~/Downloads``)."""
    target = pathlib.Path(out).expanduser() if out else _default_out_dir()
    if target.suffix in {".html", ".ipynb"}:
        # --save-dir is the folder the outputs are written into; a file name would become a folder
        raise ValueError(f"--save-dir is the output folder; {target.name} looks like a file name, pass its folder")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _default_out_dir() -> pathlib.Path:
    """Default save location: the user's ``~/Downloads`` (where a shareable artifact
    is expected and always writable), falling back to the current directory when no
    Downloads folder exists (servers, CI)."""
    downloads = pathlib.Path.home() / "Downloads"
    return downloads if downloads.is_dir() else pathlib.Path.cwd()


def _open_html(path: pathlib.Path, *, serve: bool, no_open: bool) -> None:
    """Open the HTML for the user: a self-contained file via ``file://``, or behind
    a local HTTP server when serving (required for bslz4 companions, and the only
    way a remote/SSH user can tunnel in). On a headless box, just print the path."""
    headless = sys.platform != "darwin" and not os.environ.get("DISPLAY")
    if no_open:
        print(f"wrote {path}")
        return
    if serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(path.parent))
        httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{port}/{path.name}"
        # flushed: the server blocks below, and a piped log would never show the URL
        print(f"serving {url}  (Ctrl-C to stop)", flush=True)
        if not headless:
            webbrowser.open(url)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            httpd.shutdown()
        return
    if headless:
        print(f"wrote {path}  (open it in a browser)")
        return
    webbrowser.open(path.as_uri())
    print(f"opened {path}")


if __name__ == "__main__":
    raise SystemExit(main())
