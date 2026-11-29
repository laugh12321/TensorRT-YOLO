"""Benchmark TensorRT-YOLO Community 6.4 through its official Python API.

The C++ core performs CUDA letterbox/swapRB/normalize, engine inference with
plugin-based NMS, and returns supervision Detections in one predict() call.
The bundled profiler separates CPU wall time from GPU event time per frame.
"""

import argparse
import re
import sys
import time
from pathlib import Path

from common import (
    BATCH,
    CONF_THRES,
    IMGSZ,
    IOU_THRES,
    REPO_ROOT,
    TOP_K,
    environment,
    image_paths,
    latency_stats,
    load_images,
    sha256,
    write_json,
)

sys.path.insert(0, str(REPO_ROOT))

MEAN_RE = re.compile(r"mean = ([0-9.]+) ms")


def detections_payload(results):
    images = []
    for stem, det in results:
        dets = []
        for i in range(len(det)):
            dets.append({
                "class_id": int(det.class_id[i]),
                "score": float(det.confidence[i]),
                "x1": float(det.xyxy[i][0]),
                "y1": float(det.xyxy[i][1]),
                "x2": float(det.xyxy[i][2]),
                "y2": float(det.xyxy[i][3]),
            })
        dets.sort(key=lambda d: -d["score"])
        images.append({"image": stem, "detections": dets})
    return {"scheme": "tensorrt-yolo", "images": images}


def parse_mean(text):
    match = MEAN_RE.search(text or "")
    return float(match.group(1)) if match else None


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

    import torch
    from trtyolo import TRTYOLO

    if not torch.cuda.is_available():
        raise SystemExit("torch CUDA is not available")

    images = load_images()
    model = TRTYOLO(args.engine, task="detect", device=0, profile=True)

    if args.check_only or args.dump:
        results = [(stem, model.predict(img)) for stem, img in images]
        if args.dump:
            write_json(args.dump, detections_payload(results))
        if args.check_only:
            return

    for i in range(args.warmup):
        model.predict(images[i % len(images)][1])
    torch.cuda.synchronize()

    latencies = []
    t_start = time.perf_counter()
    for i in range(args.iters):
        img = images[i % len(images)][1]
        t0 = time.perf_counter()
        model.predict(img)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    wall = time.perf_counter() - t_start

    throughput_str, cpu_str, gpu_str = model.profile()
    stats = latency_stats(latencies)
    payload = {
        "scheme": "tensorrt-yolo",
        "backend": "trtyolo-python",
        "engine": args.engine,
        "engine_sha256": sha256(Path(args.engine)),
        "round": args.round,
        "iters": args.iters,
        "warmup": args.warmup,
        "batch": BATCH,
        "imgsz": IMGSZ,
        "precision": "FP16",
        "conf": CONF_THRES,
        "iou": IOU_THRES,
        "max_det": TOP_K,
        "images": [p.stem for p in image_paths()],
        "latency": stats,
        "qps": 1000.0 / stats["mean_ms"],
        "wall_seconds": wall,
        "profiler": {
            "throughput": throughput_str,
            "cpu_latency": cpu_str,
            "gpu_latency": gpu_str,
            "cpu_mean_ms": parse_mean(cpu_str),
            "gpu_mean_ms": parse_mean(gpu_str),
        },
        "stage_ms": {
            "gpu_pipeline": parse_mean(gpu_str),
            "cpu_pipeline": parse_mean(cpu_str),
        },
        "latencies_ms": latencies,
        "environment": environment(),
    }
    write_json(args.out, payload)
    print(f"tensorrt-yolo round {args.round}: mean={stats['mean_ms']:.3f} ms "
          f"qps={payload['qps']:.1f} sd={stats['sd_ms']:.3f} "
          f"gpu={payload['stage_ms']['gpu_pipeline']} cpu={payload['stage_ms']['cpu_pipeline']}")


if __name__ == "__main__":
    main()
