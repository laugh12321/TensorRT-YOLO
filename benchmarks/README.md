# YOLO11n deployment benchmark

English · [中文](README.cn.md)

End-to-end comparison of three TensorRT deployment paths for the same model,
weights, and GPU. Retained results can be traced to `raw/*.json`, `logs/*.log`
and `throughput-summary.json`.

## Schemes

| Scheme | Path under test |
|---|---|
| Ultralytics | Official `YOLO(...).export(format="engine")` + `YOLO(engine).predict()` Python pipeline |
| TensorRT-Alpha | `IModel` C++ API (`yolov11` detector), original ONNX without embedded NMS |
| TensorRT-YOLO | Community 6.4 C++ `predict()` benchmark, default CUDA Graph path |
| TensorRT-YOLO Pro | Professional `d4f3e97`, synchronous (in-flight 1) and dual-frame (in-flight 2); see the report |

The retained run uses YOLO11n Detect and Segment, FP16, static batch 1, 640×640,
with a dummy input filled with 114. Professional results are included in
`throughput-summary.json` and the tables below.

## Environment (locked for this run)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 (10240 MiB), SM 8.6 |
| Clock | SM 1965 MHz (not locked), memory 9701 MHz |
| OS | Linux container (`/workspace` mounted from `D:\`) |
| CUDA Toolkit | 12.6.20 |
| TensorRT | 10.3.0 |
| Ultralytics | 8.4.220 |
| TensorRT-Alpha | commit `f7e92a58` |
| TensorRT-YOLO | Community 6.4, commit `a011c1b5` |
| TensorRT-YOLO Pro | commit `d4f3e97` |

The run was executed in the separate TensorRT-YOLO-Pro project. This directory
retains the original measurements, logs and summary, but not the engine assets
or the Markdown report.

## Fixed inputs

The retained run uses a 640×640 BGR dummy input filled with 114. Image decoding
is outside the measured region.

## Export and build commands

Weights → ONNX (shared by TensorRT-Alpha and TensorRT-YOLO):

```bash
yolo export model=benchmarks/weights/yolo11n.pt format=onnx imgsz=640 batch=1 \
  opset=17 simplify=True dynamic=False
```

Ultralytics engine (official exporter):

```python
YOLO("benchmarks/weights/yolo11n.pt").export(
    format="engine", imgsz=640, batch=1, half=True, dynamic=False, device=0)
```

TensorRT-Alpha engine (per its `configs/yolov11.ini` guidance):

```bash
trtexec --onnx=yolo11n.onnx --saveEngine=yolo11n.engine \
  --fp16 --noTF32 --builderOptimizationLevel=5 --tacticSources=-CUDNN,+CUBLAS_LT
```

TensorRT-YOLO engine (per the Community quick start):

```bash
trtyolo-export -i yolo11n.onnx -o yolo11n-trtyolo.onnx \
  --conf-thres 0.25 --iou-thres 0.7 --max-dets 300 -s
trtexec --onnx=yolo11n-trtyolo.onnx --saveEngine=yolo11n.engine \
  --fp16 --noTF32 --builderOptimizationLevel=5 --tacticSources=-CUDNN,+CUBLAS_LT \
  --setPluginsToSerialize
```

Notes:

- Ultralytics uses its official engine exporter as a reference and does not
  share the three-side build settings.
- Professional uses `--staticPlugins` without serializing plugins into the
  engine; Community uses `--setPluginsToSerialize`.
- Alpha Segment leaves NMS and mask decoding outside the engine and uses a
  different ONNX source, so its Segment result is not a same-asset A/B test.

## Consistency gate

The accuracy gate was not run. The report records this limitation; the earlier
image-based consistency artifacts are not retained.

## Measurement protocol

- Each round runs in a separate OS process per scheme.
- Warmup: 100 frames, discarded.
- 5 rounds × 1000 frames, with 10 seconds between rounds. Fixed order:
  Community, Pro in-flight 1, Pro in-flight 2, Alpha, Ultralytics.
- End-to-end latency is wall-clock time around one inference/API cycle.
  Includes preprocessing, engine inference, and postprocessing; excludes image
  decoding and rendering.
- Per-round result = arithmetic mean of 1000 frames. Final result = arithmetic
  mean of the 5 round means; SD/min/max are computed across the 5 round means.
- Final QPS is the arithmetic mean of the five round QPS values.
- Delta in the Detect table is reported against the Ultralytics baseline.
- Timing boundaries differ: the Python Ultralytics path includes interpreter
  and PyTorch tensor overhead, so cross-scheme latency is a trend comparison.
- Stage attribution was not measured in this run.

## Layout

```
benchmarks/
  throughput-summary.json  per-round QPS / frame ms, means, SD and CV
  results-detect.txt      Detect round records
  results-segment.txt     Segment round records
  raw/*.json              50 primary + 20 full-detail per-round JSON files
  logs/*.log              50 per-round logs
  scripts/generate_visuals.py  bilingual README chart renderer
```

## Visuals

Regenerate the Detect SVG charts and JSON snapshot from the retained summary:

```bash
python benchmarks/scripts/generate_visuals.py
```

`generate_visuals.py` writes the Detect ladder SVG used in the README
(Ultralytics → Alpha → Community → Professional dual-frame) and keeps the
Community → Professional Detect/Segment chart available for later use.
Stage timings were not measured in this run.

## Results

<!-- BENCH-RESULTS:START -->
### Detect

| Scheme | Version / commit | Mean (ms) | SD (ms) | Min (ms) | Max (ms) | Mean QPS | Latency improvement |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics | 8.4.220 | 1.949 | 0.057 | 1.879 | 2.025 | 513.6 | baseline |
| TensorRT-Alpha | v2.0 f7e92a5 | 1.907 | 0.129 | 1.726 | 2.123 | 526.6 | +2.1% |
| TensorRT-YOLO | 6.4 a011c1b5 | 1.065 | 0.027 | 1.030 | 1.093 | 939.5 | +45.3% |
| TensorRT-YOLO Pro (sync) | d4f3e97 | 0.964 | 0.012 | 0.953 | 0.986 | 1037.8 | +50.5% |
| TensorRT-YOLO Pro (dual-frame) | d4f3e97 | 0.902 | 0.015 | 0.887 | 0.927 | 1108.7 | +53.7% |

### Segment

| Scheme | Version / commit | Mean (ms) | SD (ms) | Min (ms) | Max (ms) | Mean QPS | Latency improvement |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics | 8.4.220 | 5.879 | 0.055 | 5.781 | 5.945 | 170.1 | baseline |
| TensorRT-YOLO | 6.4 a011c1b5 | 3.819 | 0.049 | 3.750 | 3.879 | 261.9 | +35.0% |
| TensorRT-YOLO Pro (sync) | d4f3e97 | 3.240 | 0.027 | 3.206 | 3.281 | 308.7 | +44.9% |
| TensorRT-YOLO Pro (dual-frame) | d4f3e97 | 3.142 | 0.026 | 3.110 | 3.176 | 318.3 | +46.6% |
| TensorRT-Alpha | v2.0 f7e92a5 | 2.335 | 0.073 | 2.247 | 2.464 | 428.6 | +60.3% |

Mean latency is the arithmetic mean of the round means; SD, min and max are
across those round means. Raw per-round values:
`raw/`, `logs/` and `results-*.txt`.
<!-- BENCH-RESULTS:END -->

See `throughput-summary.json` for the authoritative numbers.

## Caveats

- The four harnesses do not share an identical timing boundary. Cross-scheme
  latency is a trend comparison, not a strict same-boundary measurement.
- The container could not lock clocks; absolute values are not directly
  comparable with lock-clock runs.
- Alpha Detect varies from 471.14 to 579.22 QPS between rounds (23%); quote its
  mean rather than an individual round.
- Alpha Segment does not embed NMS and uses a different ONNX source, so its lead
  cannot be attributed to a runtime-library change.
- The accuracy gate was not run in this round.
- Results vary with GPU, driver, CUDA, TensorRT version, clocks, and input size.
