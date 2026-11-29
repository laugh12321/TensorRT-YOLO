"""Export ONNX/TensorRT engines for the three benchmark schemes.

All schemes start from the same Ultralytics YOLO11n Detect weights, FP16,
batch=1, 640x640. Each scheme uses its official export/build path.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import (
    ENGINES_DIR,
    RESULTS_DIR,
    TRTEXEC,
    WEIGHTS_DIR,
    environment,
    package_version,
    read_json,
    sha256,
    write_json,
)

WEIGHTS = WEIGHTS_DIR / "yolo11n.pt"
ONNX_DIR = ENGINES_DIR / "_onnx"
RAW_ONNX = ONNX_DIR / "yolo11n.onnx"
ULTRA_ENGINE = ENGINES_DIR / "ultralytics" / "yolo11n.engine"
ALPHA_ENGINE = ENGINES_DIR / "tensorrt-alpha" / "yolo11n.engine"
TRTYOLO_RAW_ONNX = ENGINES_DIR / "tensorrt-yolo" / "yolo11n.onnx"
TRTYOLO_ONNX = ENGINES_DIR / "tensorrt-yolo" / "yolo11n-trtyolo.onnx"
TRTYOLO_ENGINE = ENGINES_DIR / "tensorrt-yolo" / "yolo11n.engine"


def run(cmd, log_name):
    log_path = RESULTS_DIR / "logs" / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(str(c) for c in cmd))
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("+ " + " ".join(str(c) for c in cmd) + "\n")
        log.flush()
        proc = subprocess.run(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log.write(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}); see {log_path}")
    return proc.stdout


def export_onnx():
    if RAW_ONNX.exists():
        return
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    RAW_ONNX.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "from ultralytics import YOLO;"
        f"m = YOLO(r'{WEIGHTS}');"
        f"p = m.export(format='onnx', imgsz=640, batch=1, half=False,"
        f" dynamic=False, simplify=True, opset=17, device={device!r});"
        "print('EXPORTED', p)"
    )
    run([sys.executable, "-c", code], "export_onnx.log")
    produced = Path(str(WEIGHTS.with_suffix(".onnx")))
    if not produced.exists():
        raise SystemExit(f"expected ONNX at {produced}")
    shutil.move(str(produced), str(RAW_ONNX))


def export_ultralytics():
    if ULTRA_ENGINE.exists():
        return
    ULTRA_ENGINE.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "from ultralytics import YOLO;"
        f"m = YOLO(r'{WEIGHTS}');"
        "p = m.export(format='engine', imgsz=640, batch=1, half=True,"
        " dynamic=False, device=0);"
        "print('EXPORTED', p)"
    )
    run([sys.executable, "-c", code], "export_ultralytics.log")
    produced = Path(str(WEIGHTS.with_suffix(".engine")))
    if not produced.exists():
        raise SystemExit(f"expected engine at {produced}")
    shutil.move(str(produced), str(ULTRA_ENGINE))


def build_engine(onnx_path: Path, engine_path: Path, extra_args, log_name):
    if engine_path.exists():
        return
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", *extra_args]
    run(cmd, log_name)


def export_tensorrt_alpha():
    build_engine(RAW_ONNX, ALPHA_ENGINE, ["--fp16", "--noTF32"], "export_tensorrt_alpha.log")


def export_tensorrt_yolo():
    if not TRTYOLO_ONNX.exists():
        TRTYOLO_RAW_ONNX.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RAW_ONNX, TRTYOLO_RAW_ONNX)
        cli = Path(sys.executable).with_name("Scripts") / "trtyolo-export.exe"
        run(
            [cli, "-i", TRTYOLO_RAW_ONNX, "-o", TRTYOLO_ONNX,
             "--conf-thres", "0.25", "--iou-thres", "0.7", "--max-dets", "300", "-s"],
            "export_trtyolo_onnx.log",
        )
    build_engine(TRTYOLO_ONNX, TRTYOLO_ENGINE, ["--fp16"], "export_trtyolo_engine.log")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="all",
                        choices=["all", "ultralytics", "tensorrt-alpha", "tensorrt-yolo"])
    args = parser.parse_args()

    if not WEIGHTS.exists():
        raise SystemExit(f"missing weights: {WEIGHTS}")
    if not TRTEXEC.exists():
        raise SystemExit(f"missing trtexec: {TRTEXEC}")

    export_onnx()
    if args.scheme in ("all", "ultralytics"):
        export_ultralytics()
    if args.scheme in ("all", "tensorrt-alpha"):
        export_tensorrt_alpha()
    if args.scheme in ("all", "tensorrt-yolo"):
        export_tensorrt_yolo()

    record = {
        "generated_at": environment()["timestamp_utc"],
        "weights": {
            "path": str(WEIGHTS),
            "sha256": sha256(WEIGHTS),
            "bytes": WEIGHTS.stat().st_size,
        },
        "onnx": {"path": str(RAW_ONNX), "sha256": sha256(RAW_ONNX)},
        "engines": {},
        "versions": {
            "ultralytics": package_version("ultralytics"),
            "trtyolo-export": package_version("trtyolo-export"),
            "tensorrt_python": package_version("tensorrt"),
        },
        "trtexec": str(TRTEXEC),
    }
    for name, path in (
        ("ultralytics", ULTRA_ENGINE),
        ("tensorrt-alpha", ALPHA_ENGINE),
        ("tensorrt-yolo", TRTYOLO_ENGINE),
    ):
        if path.exists():
            record["engines"][name] = {
                "path": str(path),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
    if TRTYOLO_ONNX.exists():
        record["trtyolo_onnx_sha256"] = sha256(TRTYOLO_ONNX)

    write_json(RESULTS_DIR / "export.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
