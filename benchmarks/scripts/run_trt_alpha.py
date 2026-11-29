"""Benchmark TensorRT-Alpha (yolov11 detect) through its official model API.

A small C++ harness (harness/trt_alpha_bench.cpp) drives IModel::setBatch /
preprocess / infer / postprocess on pre-decoded raw BGR frames, so image
decoding and disk I/O stay outside the measured region. It is compiled against
TensorRT-Alpha's public headers and trt_alpha_core; the inference implementation
is untouched.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from common import (
    BATCH,
    CONF_THRES,
    IMGSZ,
    IOU_THRES,
    RESULTS_DIR,
    TOP_K,
    TRT_ALPHA_SOURCE,
    environment,
    git_commit,
    image_paths,
    latency_stats,
    load_images,
    read_json,
    sha256,
    write_json,
)

HARNESS = Path(__file__).resolve().parents[1] / "harness" / "build" / "Release" / "trt_alpha_bench.exe"
INPUTS_DIR = RESULTS_DIR / "trt_alpha_inputs"
MANIFEST = INPUTS_DIR / "manifest.txt"


def prepare_inputs():
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for stem, img in load_images():
        bin_path = INPUTS_DIR / f"{stem}.bin"
        if not bin_path.exists():
            bin_path.write_bytes(img.tobytes())
        h, w = img.shape[:2]
        lines.append(f"{bin_path} {w} {h}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dump")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if not HARNESS.exists():
        raise SystemExit(f"missing harness binary: {HARNESS}; run build_harness.ps1 first")
    prepare_inputs()

    iters = 1 if args.check_only else args.iters
    warmup = 0 if args.check_only else args.warmup
    raw_out = RESULTS_DIR / "raw" / f".alpha-harness-r{args.round}.json"
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(HARNESS),
        "--engine", args.engine,
        "--manifest", str(MANIFEST),
        "--iters", str(iters),
        "--warmup", str(warmup),
        "--conf", str(CONF_THRES),
        "--iou", str(IOU_THRES),
        "--topk", str(TOP_K),
        "--out", str(raw_out),
    ]
    if args.dump:
        cmd += ["--dump", args.dump]
    print("+", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"trt_alpha_bench failed ({proc.returncode})")
    if args.check_only:
        return

    raw = read_json(raw_out)
    stats = {
        "mean_ms": raw["mean_ms"],
        "sd_ms": raw["sd_ms"],
        "min_ms": raw["min_ms"],
        "max_ms": raw["max_ms"],
        "p50_ms": raw["p50_ms"],
        "p90_ms": raw["p90_ms"],
        "p99_ms": raw["p99_ms"],
    }
    payload = {
        "scheme": "tensorrt-alpha",
        "backend": "trt-alpha-cpp-harness",
        "engine": args.engine,
        "engine_sha256": sha256(Path(args.engine)),
        "engine_commit": git_commit(TRT_ALPHA_SOURCE),
        "round": args.round,
        "iters": raw["iters"],
        "warmup": raw["warmup"],
        "batch": BATCH,
        "imgsz": IMGSZ,
        "precision": "FP16",
        "conf": raw["conf"],
        "iou": raw["iou"],
        "max_det": TOP_K,
        "images": [p.stem for p in image_paths()],
        "latency": stats,
        "qps": raw["qps"],
        "stage_ms": {
            "preprocess": raw["stage_pre_ms"],
            "inference": raw["stage_infer_ms"],
            "postprocess": raw["stage_post_ms"],
            "setbatch": raw["stage_setbatch_ms"],
        },
        "latencies_ms": raw["latencies_ms"],
        "environment": environment(),
    }
    write_json(args.out, payload)
    print(f"tensorrt-alpha round {args.round}: mean={stats['mean_ms']:.3f} ms "
          f"qps={payload['qps']:.1f} sd={stats['sd_ms']:.3f} "
          f"pre={payload['stage_ms']['preprocess']:.3f} "
          f"infer={payload['stage_ms']['inference']:.3f} "
          f"post={payload['stage_ms']['postprocess']:.3f}")


if __name__ == "__main__":
    main()
