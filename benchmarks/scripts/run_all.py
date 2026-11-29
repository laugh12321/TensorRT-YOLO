"""End-to-end reproducibility driver.

Steps (each can be skipped):
  1. download + hash-check fixed weights/images
  2. build TensorRT-Alpha and the harness
  3. build the TensorRT-YOLO Python module
  4. export ONNX/engines for all three schemes
  5. run consistency gate + 5 rounds x 1000 frames
  6. engine-only trtexec measurements
  7. render bilingual GIF/PNG + README table snapshot

Typical use on a prepared machine:
  python run_all.py --skip-build
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def run(script, *args):
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{script} failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-setup", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--skip-engine-only", action="store_true")
    args = parser.parse_args()

    if not args.skip_setup:
        run("setup_assets.py")
    if not args.skip_build:
        run("build_trt_alpha.py")
        run("build_harness.py")
        run("build_trtyolo.py")
    if not args.skip_export:
        run("export_models.py")
    if not args.skip_bench:
        run("run_benchmarks.py")
    if not args.skip_engine_only:
        run("run_engine_only.py")
    run("generate_visuals.py")


if __name__ == "__main__":
    main()
