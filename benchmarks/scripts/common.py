"""Shared helpers for the TensorRT-YOLO README benchmark."""

import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parent
WEIGHTS_DIR = BENCH_ROOT / "weights"
IMAGES_DIR = BENCH_ROOT / "inputs" / "images"
ENGINES_DIR = BENCH_ROOT / "engines"
RESULTS_DIR = BENCH_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
DETECTIONS_DIR = RESULTS_DIR / "detections"

CONF_THRES = 0.25
IOU_THRES = 0.7
TOP_K = 300
IMGSZ = 640
BATCH = 1
WARMUP = 100
ITERS = 1000
ROUNDS = 5

SCHEMES = ["ultralytics", "tensorrt-alpha", "tensorrt-yolo"]
LABELS = {
    "ultralytics": "Ultralytics",
    "tensorrt-alpha": "TensorRT-Alpha",
    "tensorrt-yolo": "TensorRT-YOLO",
    "tensorrt-yolo-community": "TensorRT-YOLO",
}

TRT_ROOT = Path(os.environ.get("TRT_ROOT", r"C:\Program Files\NVIDIA GPU Computing Toolkit\TensorRT\v10.3.0.26"))
TRTEXEC = TRT_ROOT / "bin" / "trtexec.exe"
TRT_ALPHA_SOURCE = Path(os.environ.get("TRT_ALPHA_SOURCE", r"D:\Tools\TensorRT-Alpha"))
TRT_ALPHA_BUILD = Path(os.environ.get("TRT_ALPHA_BUILD", r"D:\Tools\TensorRT-Alpha\build"))
PYTHON = Path(sys.executable)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_paths():
    paths = sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit(f"no input images under {IMAGES_DIR}; run setup first")
    return paths


def load_images():
    import cv2

    images = []
    for path in image_paths():
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"cannot read image: {path}")
        images.append((path.stem, img))
    return images


def latency_stats(values):
    values = sorted(values)
    n = len(values)
    mean = sum(values) / n
    sd = statistics.stdev(values) if n > 1 else 0.0
    pct = lambda p: values[min(n - 1, int(p * (n - 1)))]
    return {
        "mean_ms": mean,
        "sd_ms": sd,
        "min_ms": values[0],
        "max_ms": values[-1],
        "p50_ms": pct(0.50),
        "p90_ms": pct(0.90),
        "p99_ms": pct(0.99),
    }


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def git_commit(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "not installed"


def environment():
    import cv2
    import numpy as np
    import tensorrt

    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            "ultralytics": package_version("ultralytics"),
            "torch": package_version("torch"),
            "torchvision": package_version("torchvision"),
            "tensorrt": tensorrt.__version__,
            "numpy": np.__version__,
            "opencv-python": cv2.__version__,
            "trtyolo-export": package_version("trtyolo-export"),
            "supervision": package_version("supervision"),
        },
        "cuda_toolkit": os.environ.get("CUDA_PATH", "unknown"),
        "tensorrt_root": str(TRT_ROOT),
        "tensorrt_yolo_commit": git_commit(REPO_ROOT),
        "tensorrt_alpha_commit": git_commit(TRT_ALPHA_SOURCE),
        "gpu": gpu_info(),
    }
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
        info["nvidia_smi_gpus"] = out
    except Exception:
        info["nvidia_smi_gpus"] = []
    return info


def gpu_info():
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False, "torch": torch.__version__}
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return {
            "available": True,
            "name": props.name,
            "capability": f"{props.major}.{props.minor}",
            "total_memory_mib": props.total_memory // (1024 * 1024),
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "error": str(exc)}


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


SCORE_TOL = 0.03
IOU_TOL = 0.90


def compare_detections(reference, candidate):
    """Compare two {image: [detection]} dicts; returns a report dict."""
    report = {"ok": True, "images": [], "score_tol": SCORE_TOL, "iou_tol": IOU_TOL}
    for name in reference:
        ref = sorted(reference[name], key=lambda d: -d["score"])
        cand = sorted(candidate.get(name, []), key=lambda d: -d["score"])
        entry = {
            "image": name,
            "reference_count": len(ref),
            "candidate_count": len(cand),
            "count_match": len(ref) == len(cand),
            "max_score_diff": 0.0,
            "min_iou": 1.0,
            "class_mismatches": 0,
        }
        if len(ref) != len(cand):
            report["ok"] = False
        for r, c in zip(ref, cand):
            if r["class_id"] != c["class_id"]:
                entry["class_mismatches"] += 1
                report["ok"] = False
            entry["max_score_diff"] = max(entry["max_score_diff"], abs(r["score"] - c["score"]))
            iou = box_iou(
                (r["x1"], r["y1"], r["x2"], r["y2"]),
                (c["x1"], c["y1"], c["x2"], c["y2"]),
            )
            entry["min_iou"] = min(entry["min_iou"], iou)
        if entry["max_score_diff"] > SCORE_TOL or entry["min_iou"] < IOU_TOL:
            report["ok"] = False
        report["images"].append(entry)
    return report


def index_detections(payload):
    """Normalize a detections JSON payload to {image: [...]}."""
    return {img["image"]: img["detections"] for img in payload["images"]}
