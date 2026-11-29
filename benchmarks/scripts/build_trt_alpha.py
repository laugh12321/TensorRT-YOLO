"""Clone and build TensorRT-Alpha v2.0 with the exact options used here.

The official docs target TensorRT 10.16/CUDA 12.9; this build intentionally uses
the locally installed TensorRT 10.3/CUDA 12.6 toolchain. OpenCV is disabled
because the benchmark harness feeds pre-decoded frames and never renders.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from common import TRT_ALPHA_BUILD, TRT_ALPHA_SOURCE, TRT_ROOT

PINNED_COMMIT = "f7e92a5"  # TensorRT-Alpha v2.0 tag
REPO_URL = "https://github.com/FeiYull/TensorRT-Alpha.git"


def run(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-clone", action="store_true")
    args = parser.parse_args()

    if not args.skip_clone and not (TRT_ALPHA_SOURCE / "CMakeLists.txt").exists():
        run(["git", "clone", "--recursive", REPO_URL, TRT_ALPHA_SOURCE])
    run(["git", "-C", TRT_ALPHA_SOURCE, "checkout", PINNED_COMMIT])

    run([
        "cmake", "-S", TRT_ALPHA_SOURCE, "-B", TRT_ALPHA_BUILD,
        "-G", "Visual Studio 17 2022", "-A", "x64",
        f"-DTensorRT_ROOT={TRT_ROOT}",
        "-DTRT_ALPHA_WITH_OPENCV=OFF",
        "-DTRT_ALPHA_CUDA_ARCH=75",
    ])
    run(["cmake", "--build", TRT_ALPHA_BUILD, "--config", "Release", "--parallel"])

    core = TRT_ALPHA_BUILD / "lib" / "Release" / "trt_alpha_core.lib"
    if not core.exists():
        raise SystemExit(f"build finished but {core} is missing")
    print(f"core: {core}")


if __name__ == "__main__":
    sys.exit(main())
