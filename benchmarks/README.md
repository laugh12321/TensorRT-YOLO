# YOLO11n Deployment & SAHI Benchmarks

English · [中文](README.cn.md)

End-to-end comparison of TensorRT deployment paths for the same model, weights,
and GPU, together with accuracy consistency gates, VisDrone2019-DET-val SAHI,
multi-model Ensemble, and Python binding (`pybind11` vs `nanobind`) results.
Every number in the root README traces to `throughput-summary.json`,
`accuracy-summary.json`, `sahi-summary.json`, `ensemble-summary.json`,
`pybind-summary.json`, and `logs/`.

## Schemes

| Scheme | Path under test |
|---|---|
| Ultralytics | Official `YOLO(...).export(format="engine")` + `YOLO(engine).predict()` Python pipeline |
| TensorRT-Alpha | `IModel` C++ API (`yolov11` detector), original ONNX without embedded NMS |
| TensorRT-YOLO Community | Community 6.4 (`a011c1b5`) C++ `predict()` benchmark |
| TensorRT-YOLO Pro | Professional (`4cd8b75`), synchronous (`in-flight 1`) and dual-frame (`in-flight 2`) with CUDA Graph (`EfficientMask_TRT` v1 for Segment) |

The throughput run uses YOLO11n Detect and Segment, FP16, static batch 1,
640×640, with a dummy BGR input filled with 114. Accuracy gates run on COCO128,
COCO128-seg, and FP32 golden inputs; SAHI runs on the full VisDrone2019-DET-val
split (548 images, 38,759 GT boxes).

## Environment (locked for this run)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 (24564 MiB), SM 8.9 |
| Clock | Locked `SM 2520 MHz` / `Mem 10501 MHz` (verified via per-round `*-gpu-{before,after}.csv`) |
| OS | Bare-metal Linux |
| CUDA Runtime / Driver | 12.6 / 570.86.15 |
| TensorRT | 10.3.0 |
| Ultralytics | 8.4.239 |
| TensorRT-Alpha | v2.0, commit `f7e92a5` |
| TensorRT-YOLO Community | 6.4, commit `a011c1b5` |
| TensorRT-YOLO Pro | commit `4cd8b75` (`trtyolo-export` `23f094d`) |

The run was executed on bare-metal Linux in the separate TensorRT-YOLO-Pro
project (`20261224-chunk3-clean`). This directory retains the sanitized
per-round logs (host path prefixes normalized to `<workspace>`), per-round GPU
telemetry CSVs, and structured JSON summaries, without engine binaries or large
per-frame prediction dumps.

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
  --fp16 --noTF32 --builderOptimizationLevel=5
```

TensorRT-YOLO engine (Community quick start):

```bash
trtyolo-export -i yolo11n.onnx -o yolo11n-trtyolo.onnx \
  --conf-thres 0.25 --iou-thres 0.7 --max-dets 300 -s
trtexec --onnx=yolo11n-trtyolo.onnx --saveEngine=yolo11n.engine \
  --fp16 --noTF32 --builderOptimizationLevel=5 \
  --setPluginsToSerialize
```

Notes:

- Ultralytics uses its official `format="engine"` exporter as the reference path
  and does not share the `trtexec` flags above.
- Professional uses `--staticPlugins` without serializing plugins into the
  engine; Community uses `--setPluginsToSerialize`.
- Alpha Segment leaves NMS and mask decoding outside the engine and uses a
  different ONNX source, so its Segment latency is not a same-asset A/B test.

## Measurement protocol

- **Pre-heat & warmup**: 3000-frame GPU pre-heat before the matrix, plus 300
  warmup frames discarded per process.
- **Rounds**: 5 rounds × 1000 frames per scheme, each round in a fresh OS
  process with rotated scheme order and a 10 s cool-down between rounds.
- **Scope**: end-to-end single-frame wall-clock latency = preprocessing +
  inference + postprocessing (excluding disk image decoding and rendering).
- **Statistics**: per-round latency = arithmetic mean of 1000 frames; final mean
  latency = arithmetic mean of the 5 round means; SD / min / max are computed
  across the 5 round means; `Mean QPS = 1000 / Mean (ms)`.
- **Baseline**: `QPS vs baseline` is reported against the Ultralytics TensorRT
  engine baseline.
- **Timing boundaries**: Python Ultralytics includes interpreter and PyTorch
  tensor overhead, so cross-scheme latency is a trend comparison.

## Layout

```text
benchmarks/
  README.md / README.cn.md        this documentation (EN / ZH)
  throughput-summary.json         Detect & Segment per-round metrics, means, SD, CV, and mean QPS
  accuracy-summary.json           COCO128 / COCO128-seg AP and FP32 golden / preprocess alignment gates
  sahi-summary.json               VisDrone2019-DET-val SAHI per-resolution latency, AP, and box-match summary
  ensemble-summary.json           Pro multi-model Ensemble 3-round throughput summary
  pybind-summary.json             Python binding comparison (Community pybind11 vs Pro nanobind)
  logs/detect/*.{log,csv}         25 per-round logs (with embedded JSON + 1000 latencies) & 50 GPU telemetry CSVs
  logs/segment/*.{log,csv}        25 per-round logs (with embedded JSON + 1000 latencies) & 50 GPU telemetry CSVs
  logs/sahi/*/*.json              sanitized VisDrone2019-DET-val SAHI summary, timing, metrics, and box-match JSONs
  logs/ensemble/*.json            18 per-round Ensemble JSON records (3 rounds × 6 configs)
  logs/pybind/*.json              5 isolated-env Python binding benchmark JSONs
  scripts/generate_visuals.py     bilingual README SVG chart renderer
```

## Visuals

Regenerate the bilingual README SVG charts and JSON snapshot from
`throughput-summary.json` and `sahi-summary.json`:

```bash
python benchmarks/scripts/generate_visuals.py
```

`generate_visuals.py` renders `assets/readme/benchmark-compare.{en,zh}.svg`
(Detect throughput ladder), `assets/readme/performance.{en,zh}.svg`
(Community → Pro Detect & Segment comparison), and
`assets/readme/sahi-compare.{en,zh}.svg` (VisDrone2019-DET-val SAHI latency).

## Throughput Results

<!-- BENCH-RESULTS:START -->
### Detect (YOLO11n, FP16, static batch 1, 640×640)

| Scheme | Version / commit | Mean (ms) | SD (ms) | Min (ms) | Max (ms) | Mean QPS | QPS vs baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics (TensorRT engine) | 8.4.239 | 1.506 | 0.051 | 1.451 | 1.561 | 664.0 | baseline |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.925 | 0.029 | 0.900 | 0.959 | 1080.8 | +62.8% |
| TensorRT-YOLO Community | 6.4 a011c1b5 | 0.855 | 0.003 | 0.851 | 0.859 | 1170.1 | +76.2% |
| TensorRT-YOLO Pro (sync) | 4cd8b75 | 0.622 | 0.001 | 0.621 | 0.624 | 1606.5 | +141.9% |
| TensorRT-YOLO Pro (dual-frame) | 4cd8b75 | 0.620 | 0.001 | 0.620 | 0.622 | 1612.1 | +142.8% |

### Segment (YOLO11n-seg, FP16, static batch 1, 640×640)

| Scheme | Version / commit | Mean (ms) | SD (ms) | Min (ms) | Max (ms) | Mean QPS | QPS vs baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics (TensorRT engine) | 8.4.239 | 1.604 | 0.061 | 1.519 | 1.667 | 623.5 | baseline |
| TensorRT-YOLO Community | 6.4 a011c1b5 | 2.614 | 0.002 | 2.611 | 2.617 | 382.5 | -38.7% |
| TensorRT-YOLO Pro (sync) | 4cd8b75 | 0.713 | 0.001 | 0.712 | 0.714 | 1402.0 | +124.8% |
| TensorRT-YOLO Pro (dual-frame) | 4cd8b75 | 0.711 | 0.001 | 0.710 | 0.712 | 1406.9 | +125.6% |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.911 | 0.012 | 0.901 | 0.930 | 1097.8 | +76.1% |

Mean latency is the arithmetic mean of the 5 round means; SD, min, and max are
computed across those round means; `Mean QPS = 1000 / Mean (ms)`. Compared with
Community 6.4, Pro dual-frame delivers **+37.8%** QPS on Detect and **+267.8%
(3.68×)** QPS on Segment. Raw per-round records: `logs/detect/` and `logs/segment/`.
<!-- BENCH-RESULTS:END -->

See `throughput-summary.json` for full per-round numbers.

## Accuracy & Consistency Gate

Full metrics are recorded in `accuracy-summary.json`.

### Golden FP32 & Preprocessing Alignment (Pro vs Ultralytics)

- **Preprocessing alignment (`640×640`)**: `max|diff| = 0` vs both exact
  bilinear golden reference and Ultralytics `INTER_LINEAR`.
- **Preprocessing alignment (`416×416`)**: `max|diff| = 0` vs exact bilinear
  golden reference; `max|diff| = 1` (`mean|diff| = 0.062`) vs Ultralytics
  `INTER_LINEAR`.
- **FP32 detection gate (`conf=0.25`, `iou_thr=0.5`, gate: `min_iou ≥ 0.95`, `max|Δscore| ≤ 0.05`)**:
  - `640×640`: `8 / 8` matched, `min_iou = 0.9990`, `mean_iou = 0.9996`, `max|Δscore| = 0.00025` (**PASS**).
  - `416×416`: `4 / 4` matched, `min_iou = 0.9926`, `mean_iou = 0.9967`, `max|Δscore| = 0.00154` (**PASS**).

### Dataset Evaluation (COCO128 / COCO128-seg, FP16, 640×640)

| Scheme | COCO128 Detect AP50 | COCO128 Detect AP50:95 | COCO128-seg Mask AP50 | COCO128-seg Mask AP50:95 |
|---|---:|---:|---:|---:|
| Ultralytics | 0.5496 | 0.4278 | 0.4784 | 0.3332 |
| TensorRT-Alpha | 0.5500 | 0.4268 | 0.4770 | 0.3331 |
| TensorRT-YOLO Community | 0.5437 | 0.4225 | 0.3358 | 0.1381 |
| TensorRT-YOLO Pro (C++ / Python) | 0.5431 | 0.4191 | 0.4785 | 0.3245 |

## Native SAHI Results (VisDrone2019-DET-val)

Measured on all **548 images** (`38,759` GT boxes) of VisDrone2019-DET-val with
`visdrone-yolo11n`, `slice=640×640`, `overlap=0.2`, `GREEDY_NMM`, `IOS=0.5`,
`standard_pred=0`, excluding disk decode and rendering. Full breakdown is in
`sahi-summary.json`.

| Scheme (scope) | Engine / schedule | `960×540` (121) | `1360×765` (408) | `1920×1080` (19) | Overall (548) | Speedup | AP50 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics TRT Engine + official `sahi` | `static b=1` serial | 17.89 ms | 51.68 ms | 64.60 ms | 44.67 ms (22.4 FPS) | 1.00× | 0.3837 |
| Pro Python SAHI (primary) | `static b=1, if=1` | 1.95 ms | 4.91 ms | 6.33 ms | 4.30 ms (232.4 FPS) | 10.38× | 0.3880 |
| Pro Python SAHI (primary) | `static b=1, if=2` | 2.19 ms | 5.41 ms | 6.74 ms | 4.74 ms (210.8 FPS) | 9.41× | 0.3880 |
| Pro Python SAHI (micro-batch) | `dynamic mb≤4, if=2` | 1.51 ms | 2.99 ms | 3.86 ms | 2.70 ms (371.0 FPS) | 16.57× | 0.3874 |
| Pro C++ SAHI (primary) | `static b=1, if=1` | 1.54 ms | 4.70 ms | 5.06 ms | 4.02 ms (249.0 FPS) | 11.12× | 0.3880 |
| Pro C++ SAHI (primary) | `static b=1, if=2` | 1.54 ms | 4.71 ms | 5.07 ms | 4.02 ms (248.5 FPS) | 11.10× | 0.3880 |
| Pro C++ SAHI (micro-batch) | `dynamic mb≤4, if=2` | 1.04 ms | 2.82 ms | 2.56 ms | 2.41 ms (414.1 FPS) | 18.50× | 0.3874 |

- **Full-frame baseline (`640×640`)**: `AP50 = 0.2262` (`AP50:95 = 0.1424`); Pro
  SAHI reaches `AP50 = 0.3874–0.3880` (**+71.3%–71.6%** over full-frame, above
  official `sahi` `0.3837`).
- **Box consistency vs official `sahi`**: `99.7%` match rate (`34,276 / 34,375`
  dynamic; `34,269 / 34,375` static), `mean_iou = 0.9824`, `mean|Δscore| = 0.0013`.
- Sanitized per-scheme summary, timing, metrics, and box-match JSONs: `logs/sahi/`.

## Multi-Model Ensemble (Pro C++ API)

Measured on the same locked RTX 4090 (`YOLO11n` FP16, `batch=1`, `640×640`, 300
warmup frames, 3 rounds × 1000 frames). Multiple members are loaded once with
shared GPU preprocessing and input VRAM; Community Edition does not provide an
Ensemble API. Full per-round records: `ensemble-summary.json` and `logs/ensemble/`.

| Combo | Pro sync (`if=1`) Mean (ms) | Pro sync (`if=1`) QPS | Pro dual-frame (`if=2`) Mean (ms) | Pro dual-frame (`if=2`) QPS |
|---|---:|---:|---:|---:|
| **Detect ×2** | 0.7910 | 1264.2 | 0.6759 | **1479.5** |
| **Detect + Segment** | 0.9011 | 1109.8 | 0.7842 | **1275.2** |
| **Segment ×2** | 0.9628 | 1038.6 | 0.8182 | **1222.2** |

## Python Bindings (`pybind11` vs `nanobind`)

Measured in isolated Conda environments (Python 3.10.22, NumPy 2.2.6, PyTorch
2.14.1+cu126) on the same locked RTX 4090 (`YOLO11n` FP16, `batch=1`, `640×640`,
300 warmup + 1000 iterations). Full records: `pybind-summary.json` and
`logs/pybind/`.

| Dimension | Community (`pybind11`) | Pro (`nanobind`) | Comparison |
|---|---:|---:|---|
| Infer + Consume (Detect) | 1132.3 QPS (0.883 ms) | **1353.5 QPS (0.739 ms)** | +19.5%, zero-copy view |
| Infer + Consume (Segment) | 374.5 QPS (2.670 ms) | **1203.0 QPS (0.831 ms)** | **3.21×**, zero-copy view |
| 2-Thread Concurrency (Detect) | 1163.1 QPS (GIL held) | **2308.8 QPS (GIL released)** | **1.99×** |
| 2-Thread Concurrency (Segment) | 379.6 QPS (GIL held) | **2003.0 QPS (GIL released)** | **5.28×** |
| GPU Zero-Copy Input (Detect) | N/A | **1888.2 QPS (0.530 ms)** | `__cuda_array_interface__` (skips H2D) |
| GPU Zero-Copy Input (Segment) | N/A | **1612.8 QPS (0.620 ms)** | `__cuda_array_interface__` (skips H2D) |
| Async `in-flight=2` (Detect / Segment) | N/A | **1601.4 / 1402.3 QPS** | **99.18% / 99.03%** retention vs C++ |
| Ensemble (Detect + Segment, `if=2`) | N/A | **1268.1 QPS (p50 0.784 ms)** | On par with native C++ 1275.2 QPS |

## Caveats

- The four harnesses do not share an identical timing boundary. Cross-scheme
  latency is a trend comparison, not a strict same-boundary measurement.
- Alpha Segment does not embed NMS and uses a different ONNX source, so its
  Segment throughput cannot be attributed solely to the runtime library.
- COCO128 / COCO128-seg are small sanity datasets (128 images) rather than full
  COCO val2017; frozen engine score thresholds and NMS truncate recall slightly.
- Results vary with GPU, driver, CUDA, TensorRT version, clocks, and input size.
