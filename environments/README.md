# Set up a Windows PC with an NVIDIA card

> **Not for a microscope control PC.** Do not install `arina-pc.yml` on an ARINA PC that runs AutoScript. That PC
> keeps the environment it already has, built on AutoScript's own Python and NumPy; open the notebooks here on its
> existing kernel instead. This setup is for a detector or analysis PC without AutoScript.

Browse 4D-STEM scans on the GPU with `Show4DSTEM`, from source checkouts of quantem.gpu and quantem.widget.
First used on a detector PC with an RTX A400 (4 GB).

## Before you start

- [Miniforge](https://conda-forge.org/download/)
- NVIDIA driver 580 or newer (`nvidia-smi` shows the version)

Nothing else: the environment brings Python, Git, Node.js, JupyterLab and PyTorch with CUDA.

## Install

Open a **Miniforge Prompt**, go to an empty folder, and paste this one line:

```bash
curl -LO https://raw.githubusercontent.com/electronmicroscopy/quantem.widget/main/environments/arina-pc.yml && conda env create -f arina-pc.yml && call conda activate arina-pc && python -m ipykernel install --user --name arina-pc && widget build && jupyter lab src/quantem-widget/environments/browse.ipynb
```

It takes several minutes. `arina-pc.yml` installs everything, including quantem.gpu and quantem.widget as source
checkouts under `src\`; `widget build` builds the viewer; then JupyterLab opens `browse.ipynb`.

## Browse a scan

In `browse.ipynb`, set `SCAN` to your file and run the cells:

```python
SCAN = Path(r"D:\data\scan_master.h5")  # an Arina master (its data files beside it) or a .qem file
```

```python
data = io.load(SCAN)
Show4DSTEM(data)
```

The scan stays lossless and compressed on the GPU. Nothing is binned or cropped. `io.load` prints the size it takes.

## Browse a scan and run direct ptychography

`microscope/browse_arina.ipynb` (double-click `microscope/BROWSE_ARINA.bat` to open it): set `SCAN`, then

```python
viewer = Show4DSTEM.live(SCAN, latest=1, semiangle_mrad=30)
ptycho = ShowPtycho.live(viewer)
```

The viewer shows that scan alone; the panel below fits its aberrations through fifth order on the central
256 x 256 scan region and shows the whole phase. Drag the dashed fit box to fit somewhere else.

## Live: the folder the detector writes into

`live.ipynb`, beside `browse.ipynb`, holds these cells: open it with `jupyter lab src/quantem-widget/environments/live.ipynb`.

```python
viewer = Show4DSTEM.live(r"D:\data\today", latest=1)
```

Each scan appears once its files have finished arriving, and replaces the one before it. `latest=2` keeps two
scans when the card holds them; a 4 GB card holds one 512 x 512 scan. `viewer.close()` stops it.

Direct ptychography of the scan it shows, with the aberrations fitted through fifth order, is the next cell (or the
**Direct ptycho** control in the viewer):

```python
phase = viewer.direct_phase()
```

The scan needs its voltage and scan step recorded; pass what the file lacks to `live`, for example
`Show4DSTEM.live(folder, latest=1, semiangle_mrad=30)`.

## Every later session

```bash
conda activate arina-pc && jupyter lab
```

## Get new features

```bash
conda activate arina-pc && widget update
```

Then restart the notebook kernel.

## If something goes wrong

| What you see | What to do |
|---|---|
| The install line stops | Read the last lines. After fixing: `conda env update -n arina-pc -f arina-pc.yml`, then `conda activate arina-pc && widget build` |
| `No module named quantem` (or another module) in the notebook | The notebook runs another Python. Top right of the notebook, click the kernel name and choose **arina-pc**. Not listed: run `conda activate arina-pc && python -m ipykernel install --user --name arina-pc`, then reload the page |
| `No module named ...` in the prompt | Run `conda activate arina-pc` first |
| `conda` is not recognized | Use the Miniforge Prompt, not the plain Command Prompt |
| `out of memory` when loading | The scan is too large for the card once compressed, or another notebook holds the card: shut down other kernels and try again |
| The viewer area stays empty | Run `widget build`, restart the kernel, reload the browser tab |
| `widget update` says a checkout could not be fast-forwarded | That folder has local changes; nothing was changed. Keep or undo them, then run it again |

## What fits on a 4 GB card

A 512 x 512 scan on a 192 x 192 detector (19.3 GB of counts) took 2.6 GB on the card and 3.2 GB with the viewer
open, measured with 3.7 GB free. A scan with more counts compresses less and may not fit.
