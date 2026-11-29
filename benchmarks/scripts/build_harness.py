"""Build the TensorRT-Alpha benchmark harness (public API only)."""

import subprocess
import sys
from pathlib import Path

from common import BENCH_ROOT, RESULTS_DIR, TRT_ALPHA_BUILD, TRT_ALPHA_SOURCE, TRT_ROOT

HARNESS_DIR = BENCH_ROOT / "harness"
BUILD_DIR = HARNESS_DIR / "build"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")


def main():
    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    core_lib = TRT_ALPHA_BUILD / "lib" / "Release" / "trt_alpha_core.lib"
    if not core_lib.exists():
        raise SystemExit(f"missing {core_lib}; build TensorRT-Alpha first (see benchmarks/README.md)")

    run([
        "cmake", "-S", HARNESS_DIR, "-B", BUILD_DIR,
        "-G", "Visual Studio 17 2022", "-A", "x64",
        f"-DTRT_ALPHA_ROOT={TRT_ALPHA_SOURCE}",
        f"-DTRT_ALPHA_BUILD={TRT_ALPHA_BUILD}",
        f"-DTRT_PATH={TRT_ROOT}",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
    ])
    run(["cmake", "--build", BUILD_DIR, "--config", "Release", "--parallel"])

    exe = BUILD_DIR / "Release" / "trt_alpha_bench.exe"
    if not exe.exists():
        raise SystemExit(f"build finished but {exe} is missing")
    print(f"harness: {exe}")


if __name__ == "__main__":
    sys.exit(main())
