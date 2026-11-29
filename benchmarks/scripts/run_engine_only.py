"""Measure engine-only latency for each exported engine with trtexec.

This is an auxiliary number: it isolates TensorRT execution (random input,
GPU compute time) from each deployment pipeline's preprocessing/postprocessing.
The primary metric of this benchmark remains end-to-end latency measured by the
scheme runners.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys

from common import ENGINES_DIR, RESULTS_DIR, TRTEXEC, sha256, write_json

ENGINES = {
    "ultralytics": ENGINES_DIR / "ultralytics" / "yolo11n.engine",
    "tensorrt-alpha": ENGINES_DIR / "tensorrt-alpha" / "yolo11n.engine",
    "tensorrt-yolo": ENGINES_DIR / "tensorrt-yolo" / "yolo11n.engine",
}

GPU_RE = re.compile(r"GPU Compute Time: min = ([0-9.]+) ms, max = ([0-9.]+) ms, mean = ([0-9.]+) ms")
WALL_RE = re.compile(r"Latency: min = ([0-9.]+) ms, max = ([0-9.]+) ms, mean = ([0-9.]+) ms")
QPS_RE = re.compile(r"Throughput: ([0-9.]+) qps")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()

    result = {"tool": str(TRTEXEC), "iterations": args.iterations, "repeats": args.repeats, "schemes": {}}
    for scheme, engine in ENGINES.items():
        if not engine.exists():
            result["schemes"][scheme] = {"error": f"missing engine {engine}"}
            continue
        gpu_means, wall_means, qps = [], [], []
        logs = []
        for r in range(args.repeats):
            cmd = [
                str(TRTEXEC), f"--loadEngine={engine}",
                f"--iterations={args.iterations}", "--warmUp=500", "--avgRuns=1",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            logs.append(proc.stdout)
            gpu = GPU_RE.search(proc.stdout)
            wall = WALL_RE.search(proc.stdout)
            qps_match = QPS_RE.search(proc.stdout)
            if proc.returncode != 0 or not gpu:
                result["schemes"][scheme] = {
                    "error": f"trtexec failed (exit {proc.returncode})",
                    "tail": proc.stdout[-2000:],
                }
                break
            gpu_means.append(float(gpu.group(3)))
            wall_means.append(float(wall.group(3)) if wall else None)
            qps.append(float(qps_match.group(1)) if qps_match else None)
        else:
            log_dir = RESULTS_DIR / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"trtexec-{scheme}.log").write_text("\n".join(logs), encoding="utf-8")
            result["schemes"][scheme] = {
                "engine": str(engine),
                "engine_sha256": sha256(engine),
                "gpu_compute_ms_repeats": gpu_means,
                "gpu_compute_ms_mean": statistics.mean(gpu_means),
                "gpu_compute_ms_sd": statistics.stdev(gpu_means) if len(gpu_means) > 1 else 0.0,
                "wall_latency_ms_repeats": wall_means,
                "throughput_qps_repeats": qps,
            }
    write_json(RESULTS_DIR / "engine_only.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.exit(main())
