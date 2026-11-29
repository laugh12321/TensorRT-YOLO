"""Benchmark the official Ultralytics TensorRT engine pipeline.

End-to-end latency covers Ultralytics preprocessing (letterbox/BGR->RGB/HWC->CHW
on GPU), engine inference, and NMS postprocessing. Disk I/O and rendering are
excluded by loading images once before warmup.
"""

import argparse
import sys
import time

from common import (
    BATCH,
    CONF_THRES,
    IMGSZ,
    IOU_THRES,
    TOP_K,
    environment,
    image_paths,
    latency_stats,
    load_images,
    read_json,
    sha256,
    write_json,
)


def detections_payload(results, names):
    images = []
    for stem, result in results:
        boxes = result.boxes
        dets = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            order = conf.argsort()[::-1]
            for i in order:
                dets.append({
                    "class_id": int(cls[i]),
                    "class_name": names.get(int(cls[i]), str(int(cls[i]))),
                    "score": float(conf[i]),
                    "x1": float(xyxy[i][0]),
                    "y1": float(xyxy[i][1]),
                    "x2": float(xyxy[i][2]),
                    "y2": float(xyxy[i][3]),
                })
        images.append({"image": stem, "detections": dets})
    return {"scheme": "ultralytics", "images": images}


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
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise SystemExit("torch CUDA is not available; cannot benchmark GPU preprocessing")

    images = load_images()
    model = YOLO(args.engine, task="detect")
    names = model.names

    def predict_one(img):
        return model.predict(
            img, imgsz=IMGSZ, conf=CONF_THRES, iou=IOU_THRES, max_det=TOP_K,
            verbose=False, device=0,
        )[0]

    if args.check_only or args.dump:
        results = [(stem, predict_one(img)) for stem, img in images]
        if args.dump:
            write_json(args.dump, detections_payload(results, names))
        if args.check_only:
            return

    for i in range(args.warmup):
        predict_one(images[i % len(images)][1])
    torch.cuda.synchronize()

    latencies = []
    pre, infer, post = [], [], []
    t_start = time.perf_counter()
    for i in range(args.iters):
        img = images[i % len(images)][1]
        t0 = time.perf_counter()
        result = predict_one(img)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
        speed = result.speed
        pre.append(speed["preprocess"])
        infer.append(speed["inference"])
        post.append(speed["postprocess"])
    wall = time.perf_counter() - t_start

    stats = latency_stats(latencies)
    mean_stage = lambda v: sum(v) / len(v)
    payload = {
        "scheme": "ultralytics",
        "backend": "ultralytics-engine-python",
        "engine": args.engine,
        "engine_sha256": sha256(__import__("pathlib").Path(args.engine)),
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
        "stage_ms": {
            "preprocess": mean_stage(pre),
            "inference": mean_stage(infer),
            "postprocess": mean_stage(post),
        },
        "latencies_ms": latencies,
        "environment": environment(),
    }
    write_json(args.out, payload)
    print(f"ultralytics round {args.round}: mean={stats['mean_ms']:.3f} ms "
          f"qps={payload['qps']:.1f} sd={stats['sd_ms']:.3f} "
          f"pre={payload['stage_ms']['preprocess']:.3f} "
          f"infer={payload['stage_ms']['inference']:.3f} "
          f"post={payload['stage_ms']['postprocess']:.3f}")


if __name__ == "__main__":
    main()
