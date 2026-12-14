"""Hatch build hook: build frontend JS bundles automatically during pip install from git."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def _python_has_quantem_gpu(python_exe: str) -> bool:
    proc = subprocess.run(
        [python_exe, "-c", "from importlib.resources import files; p = files('quantem.gpu') / 'webgpu' / 'sources.json'; assert p.is_file()"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


def _find_conda_python() -> str | None:
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        return None
    for rel in ("bin/python", "python.exe"):
        cand = Path(prefix) / rel
        if cand.is_file():
            return str(cand)
    return None


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel":
            return

        root = Path(self.root)
        static_dir = root / "src" / "quantem" / "widget" / "static"
        if (static_dir / "show2d.js").is_file() and (static_dir / "show4dstem.js").is_file():
            return

        if not (root / "package.json").is_file():
            return

        npm = shutil.which("npm")
        if npm is None and os.environ.get("CONDA_PREFIX"):
            for rel in ("bin/npm", "npm.cmd"):
                cand = Path(os.environ["CONDA_PREFIX"]) / rel
                if cand.is_file():
                    npm = str(cand)
                    break
        if npm is None:
            raise RuntimeError(
                "Building quantem.widget from git requires Node.js/npm to compile the JS bundles. "
                "Install nodejs>=20 (e.g. `conda install -c conda-forge nodejs` or use environment-*.yml)."
            )

        env = os.environ.copy()
        npm_bin = str(Path(npm).parent)
        env["PATH"] = npm_bin + os.pathsep + env.get("PATH", "")
        tmp_gpu_dir: Path | None = None
        try:
            sibling = root.parent / "quantem.gpu" / "src"
            if env.get("QUANTEM_GPU_SRC"):
                pass
            elif (sibling / "quantem" / "gpu" / "webgpu" / "sources.json").is_file():
                env["QUANTEM_GPU_SRC"] = str(sibling)
            else:
                conda_py = _find_conda_python()
                if conda_py and _python_has_quantem_gpu(conda_py):
                    env["PYTHON"] = conda_py
                elif _python_has_quantem_gpu(sys.executable):
                    env["PYTHON"] = sys.executable
                else:
                    gpu_ref = (root / "gpu-ref.txt").read_text(encoding="utf-8").strip() if (root / "gpu-ref.txt").is_file() else "main"
                    gpu_repo = env.get("QUANTEM_GPU_REPO", "https://github.com/bobleesj/quantem.gpu.git")
                    tmp_gpu_dir = Path(tempfile.mkdtemp(prefix="quantem-gpu-src-"))
                    subprocess.run(["git", "init", "-q"], cwd=tmp_gpu_dir, check=True)
                    subprocess.run(["git", "remote", "add", "origin", gpu_repo], cwd=tmp_gpu_dir, check=True)
                    fetched = subprocess.run(
                        ["git", "fetch", "--depth", "1", "origin", gpu_ref],
                        cwd=tmp_gpu_dir,
                        check=False,
                    )
                    if fetched.returncode != 0:
                        subprocess.run(["git", "fetch", "--depth", "1", "origin", "main"], cwd=tmp_gpu_dir, check=True)
                    subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=tmp_gpu_dir, check=True)
                    env["QUANTEM_GPU_SRC"] = str(tmp_gpu_dir / "src")

            if not (root / "node_modules").is_dir():
                install_cmd = [npm, "ci", "--no-audit", "--no-fund"] if (root / "package-lock.json").is_file() else [npm, "install", "--no-audit", "--no-fund"]
                subprocess.run(install_cmd, cwd=root, env=env, check=True)

            subprocess.run([npm, "run", "build"], cwd=root, env=env, check=True)
        finally:
            if tmp_gpu_dir is not None:
                shutil.rmtree(tmp_gpu_dir, ignore_errors=True)
