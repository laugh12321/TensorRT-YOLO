"""Build the TensorRT-YOLO Community 6.4 pybind11 module with CMake (Release)."""

import subprocess
import sys
from pathlib import Path

from common import BENCH_ROOT, REPO_ROOT, RESULTS_DIR, TRT_ROOT

BUILD_DIR = BENCH_ROOT / "build" / "trtyolo"
INSTALL_DIR = BENCH_ROOT / "build" / "trtyolo-install"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")


def main():
    (RESULTS_DIR / "logs").mkdir(parents=True, exist_ok=True)
    pybind11_dir = subprocess.run(
        [sys.executable, "-m", "pybind11", "--cmakedir"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    run([
        "cmake", "-S", REPO_ROOT, "-B", BUILD_DIR,
        "-G", "Visual Studio 17 2022", "-A", "x64",
        f"-DTRT_PATH={TRT_ROOT}",
        "-DBUILD_PYTHON=ON",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-Dpybind11_DIR={pybind11_dir}",
        f"-DCMAKE_INSTALL_PREFIX={INSTALL_DIR}",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
    ])
    run(["cmake", "--build", BUILD_DIR, "--config", "Release", "--parallel", "--target", "install"])

    probe = subprocess.run(
        [sys.executable, "-c", "import trtyolo; print('trtyolo import ok')"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    print(probe.stdout, probe.stderr)
    if probe.returncode != 0:
        raise SystemExit("trtyolo import failed after build")


if __name__ == "__main__":
    sys.exit(main())
