<div align="center">
  <a href="https://trtyolo.laugh12321.cn/">
    <img src="assets/logo.svg" alt="TensorRT-YOLO" width="320">
  </a>

  <p>
    <a href="https://github.com/laugh12321/TensorRT-YOLO/releases"><img src="https://img.shields.io/github/v/release/laugh12321/TensorRT-YOLO?style=flat-square&labelColor=0d1117&color=0074d9&logo=github&label=release" alt="Release"></a>
    <a href="https://github.com/laugh12321/TensorRT-YOLO"><img src="https://img.shields.io/github/stars/laugh12321/TensorRT-YOLO?style=flat-square&labelColor=0d1117&color=12c8f5&logo=github&label=stars" alt="Stars"></a>
    <img src="https://img.shields.io/badge/C%2B%2B-17-0074d9?style=flat-square&labelColor=0d1117&logo=cplusplus&logoColor=white" alt="C++17">
    <img src="https://img.shields.io/badge/Python-3.8%2B-0ea5e9?style=flat-square&labelColor=0d1117&logo=python&logoColor=white" alt="Python 3.8+">
    <img src="https://img.shields.io/badge/TensorRT-8.6%20--%2010.x-76b900?style=flat-square&labelColor=0d1117&logo=nvidia&logoColor=white" alt="TensorRT">
    <img src="https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-30363d?style=flat-square&labelColor=0d1117" alt="Linux & Windows">
    <img src="https://img.shields.io/badge/Arch-x86__64%20%7C%20ARM-30363d?style=flat-square&labelColor=0d1117" alt="x86_64 & ARM">
  </p>

  <p>
    <a href="https://hellogithub.com/repository/942570b550824b1b9397e4291da3d17c" target="_blank" rel="noopener noreferrer"><img src="https://api.hellogithub.com/v1/widgets/recommend.svg?rid=942570b550824b1b9397e4291da3d17c&claim_uid=2AGzE4dsO8ZUD9R&theme=neutral" alt="Featured by HelloGitHub" width="240" height="52"></a>
    &nbsp;
    <a href="https://trendshift.io/repositories/16600?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-16600" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/16600/daily?language=C%2B%2B" alt="laugh12321%2FTensorRT-YOLO | Trendshift" width="240" height="53"/></a>
  </p>

  <p>
    <a href="https://trtyolo.laugh12321.cn/"><strong>Website</strong></a> ·
    <a href="https://trtyolo.laugh12321.cn/models/">Models</a> ·
    <a href="https://trtyolo.laugh12321.cn/pro/">Pro</a> ·
    <a href="https://trtyolo.laugh12321.cn/docs/">Docs</a> ·
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="README.cn.md">中文</a>
  </p>
</div>

<div align="center">
  <img src="assets/readme/hero.en.svg" alt="TensorRT-YOLO: Easier &amp; Faster YOLO Deployment Toolkit for NVIDIA" width="100%">
</div>

<br>

> [!IMPORTANT]
>
> **This repository is the Community Edition (GPL-3.0).** The Community inference API is frozen and will not receive a new runtime architecture.
> **TensorRT-YOLO Pro** is now available as a closed-source commercial edition ([Purchase on Afdian](https://afdian.com/a/laugh12321) · [International / Enterprise](mailto:laugh12321@vip.qq.com)); see [Community vs Professional](#community-vs-professional) or the [official Pro page](https://trtyolo.laugh12321.cn/pro/).

<br>

## Features

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top">
      <strong>GPU Pre/Post-Processing &amp; Pixel Alignment</strong><br>
      <sub>CUDA kernels replicate LetterBox, SwapRB, and normalization with 0-pixel error in most cases, supporting custom normalization, border padding, and pitched buffers; Detect / Pose / Segment / OBB integrate dedicated TensorRT plugins.</sub>
    </td>
    <td width="50%" valign="top">
      <strong>CUDA Graph &amp; Edge Concurrency</strong><br>
      <sub>Collapses kernel-launch overhead with CUDA Graph for stable input shapes; supports multi-context concurrency via <code>clone()</code> over a shared engine, Jetson Zero Copy, and built-in CPU/GPU profiling.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Single-Header, Zero Dependencies</strong><br>
      <sub>C++ requires only <code>trtyolo.hpp</code> with zero third-party dependencies (no direct CUDA/TensorRT linking in user code); Python and C++ share the same native core — one <code>predict()</code> call returns structs or <code>supervision</code> results.</sub>
    </td>
    <td width="50%" valign="top">
      <strong>Full YOLO Lineage &amp; Cross-Platform</strong><br>
      <sub>Covers YOLOv3 through YOLO26 plus YOLO-World, YOLOE, and YOLO-Master across Detect / Segment / Classify / Pose / OBB; supports Linux / Windows, x86_64 / ARM, TensorRT 8.6.1–10.x, shared libraries, and Docker.</sub>
    </td>
  </tr>
</table>
</div>

<p align="center">
  <sub><code>Image Input</code> &nbsp;→&nbsp; <code>CUDA Preprocessing</code> &nbsp;→&nbsp; <code>TensorRT Engine &amp; Plugin Postprocessing</code> &nbsp;→&nbsp; <code>C++ Structs / supervision</code></sub>
</p>

<br>

<!-- BENCHMARK:START -->
## Benchmarks

End-to-end single-frame latency (preprocessing + inference + postprocessing, excluding disk decode and rendering) for `YOLO11n Detect` (`FP16`, `batch=1`, `640×640`). Every scheme runs a **TensorRT engine**, including Ultralytics via official `format="engine"` export (not PyTorch `.pt`).

<div align="center">
  <img src="assets/readme/benchmark-compare.en.svg" alt="Detect throughput ladder from Ultralytics to Pro" width="100%">
</div>

<p align="center">
  <sub>RTX 4090 locked (<code>SM 2520 / Mem 10501 MHz</code>) · CUDA 12.6 · TensorRT 10.3.0 · 5 rounds × 1000 frames (fresh OS processes) · <a href="benchmarks/README.md">Full report, accuracy gates &amp; raw logs →</a></sub>
</p>

<details>
<summary>View numeric table and measurement protocol</summary>

<br>

<div align="center">

| Scheme | Version / commit | Mean latency (ms) | Mean QPS | SD (ms) | vs Baseline |
|---|---|---:|---:|---:|---:|
| Ultralytics (TensorRT engine) | 8.4.239 | 1.51 | 664.0 | 0.051 | Baseline |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.93 | 1080.8 | 0.029 | +62.8% |
| **TensorRT-YOLO Community** | 6.4 a011c1b5 | **0.85** | **1170.1** | **0.003** | **+76.2%** |
| **TensorRT-YOLO Pro** | 4cd8b75 | **0.62** | **1612.1** | **0.001** | **+142.8%** |

</div>

- **Protocol**: 3000-frame GPU pre-heat + 300 warmup frames per process, 5 rounds × 1000 frames per scheme (fresh process per round, 10 s cool-down); `Mean QPS = 1000 / mean_ms`.
- **Traceability**: [`benchmarks/throughput-summary.json`](benchmarks/throughput-summary.json) (Segment throughput, COCO128 / COCO128-seg accuracy gates, VisDrone SAHI, Ensemble, and Python binding benchmarks are archived in [`benchmarks/`](benchmarks/README.md)).

</details>
<!-- BENCHMARK:END -->

<br>

## Quick Start

Convert ONNX with [`trtyolo-export`](https://github.com/laugh12321/trtyolo-export), build an FP16 engine with `trtexec`, and run inference in a single call. Full build and task guides: [Community Docs](https://trtyolo.laugh12321.cn/docs/).

```bash
# 1. Export ONNX and build an FP16 TensorRT engine
pip install trtyolo-export
yolo export model=models/yolo11n.pt format=onnx batch=1
trtyolo-export -i models/yolo11n.onnx -o models/yolo11n-trtyolo.onnx -s
trtexec --onnx=models/yolo11n-trtyolo.onnx --saveEngine=models/yolo11n-with-plugin.engine --fp16
```

```python
# 2. Run inference in Python — returns sv.Detections directly
import cv2
import supervision as sv
from trtyolo import TRTYOLO

model = TRTYOLO("yolo11n-with-plugin.engine", task="detect", swap_rb=True)
image = cv2.imread("test_image.jpg")
result = model.predict(image)

annotated = sv.BoxAnnotator().annotate(scene=image.copy(), detections=result)
```

<details>
<summary><strong>C++ single-header inference (<code>trtyolo.hpp</code>)</strong></summary>

```cpp
#include <memory>
#include <opencv2/opencv.hpp>
#include "trtyolo.hpp"

int main() {
    trtyolo::InferOption option;
    option.enableSwapRB();

    auto detector = std::make_unique<trtyolo::DetectModel>(
        "yolo11n-with-plugin.engine", option);

    cv::Mat cv_image = cv::imread("test_image.jpg");
    trtyolo::Image input_image(cv_image.data, cv_image.cols, cv_image.rows);
    trtyolo::DetectRes result = detector->predict(input_image);
    return 0;
}
```

Use `ClassifyModel`, `SegmentModel`, `PoseModel`, and `OBBModel` for classification, segmentation, pose, and oriented object detection.

</details>

<details>
<summary><strong>Build and install from source (CMake + Python Wheel)</strong></summary>

Requirements: CUDA ≥ 11.0.1, TensorRT ≥ 8.6.1, C++17 compiler, CMake ≥ 3.18; Python bindings require Python ≥ 3.8 (pass `-D BUILD_PYTHON=OFF` for C++-only).

```bash
git clone https://github.com/laugh12321/TensorRT-YOLO.git
cd TensorRT-YOLO

pip install "pybind11[global]"
cmake -S . -B build \
  -D TRT_PATH=/your/tensorrt/dir \
  -D BUILD_PYTHON=ON \
  -D CMAKE_INSTALL_PREFIX=/your/tensorrt-yolo/install/dir
cmake --build build --config Release --parallel --target install
```

On Windows PowerShell/CMD, replace `\` with `` ` `` or `^` and add the prefix to `CMAKE_PREFIX_PATH` (`bin` to `PATH`). With `BUILD_PYTHON=ON`, install the Python wheel:

```bash
pip install --upgrade build
python -m build --wheel
pip install dist/trtyolo-*-py3-none-any.whl
```

Pose / Segment / OBB engines require `custom_plugins`; see [Community Docs](https://trtyolo.laugh12321.cn/docs/) for full commands.

</details>

<br>

## Models & Ecosystem

Covers **14 YOLO families** (YOLOv3–YOLO26, YOLO-World, YOLOE, YOLO-Master) across `Detect` · `Segment` · `Classify` · `Pose` · `OBB`. Inspect all **21 repository export paths** on the [official Models matrix](https://trtyolo.laugh12321.cn/models/) or [`trtyolo-export`](https://github.com/laugh12321/trtyolo-export/blob/main/README.md#%EF%B8%8F-model-support-list).

<div align="center">

| Resource | Purpose |
|---|---|
| [trtyolo-export](https://github.com/laugh12321/trtyolo-export) | ONNX graph adaptation and plugin injection |
| [Detect](examples/detect/) · [Segment](examples/segment/) · [Classify](examples/classify/) · [Pose](examples/pose/) · [OBB](examples/obb/) | Complete C++ & Python examples across all five vision tasks |
| [Multithreading / multiprocessing](examples/mutli_thread/) | Concurrent inference with shared TensorRT engines |
| [VideoPipe](examples/VideoPipe/) · [nndeploy](examples/nndeploy/) | Video analytics pipelines and inference workflow integration |
| [Dockerfile](Dockerfile) | Containerized deployment |

</div>

<br>

## Community vs Professional

Community Edition is free and open source for standard synchronous inference. **Professional Edition** rewrites the core runtime (TensorRT ≥ 10) for production throughput, high-resolution small objects, multi-model video streams, and offline commercial delivery.

<div align="center">
  <img src="assets/readme/performance.en.svg" alt="Community versus Pro Detect and Segment throughput" width="100%">
</div>

<br>

<div align="center">
  <img src="assets/readme/sahi-compare.en.svg" alt="Native SAHI end-to-end latency comparison: Pro vs Ultralytics + official sahi" width="100%">
</div>

<p align="center">
  <sub>Single GPU upload with on-device ROI slicing &amp; native merge (Detect / Segment / Pose / OBB) · <strong>+71.6% AP50</strong> over full-frame on VisDrone2019-DET-val, up to <strong>18.50×</strong> faster in native C++</sub>
</p>

<br>

<div align="center">

| Capability | Community | Professional |
|---|---|---|
| **Execution model** | Synchronous `predict()` | Async pipelined `submit` / `dequeue` + automatic CUDA Graph |
| **Throughput** | Detect `1170.1 QPS` · Segment `382.5 QPS` | Detect **`1612.1 QPS` (+37.8%)** · Segment **`1406.9 QPS` (+267.8% / 3.68×)** |
| **Multi-model Ensemble** | — | Single load, shared preprocessing (`Detect ×2` up to **`1479.5 QPS`**, `Detect + Segment` **`1275.2 QPS`**) |
| **Native GPU SAHI** | — | Single-upload GPU slicing &amp; merge (**`10.38× – 18.50×`** faster) |
| **Python bindings** | `pybind11` (host copy, GIL held) | `nanobind` zero-copy views, GPU input **`1888.2 / 1612.8 QPS`**, 2-thread **`1.99× / 5.28×`** |
| **DeepStream plugin** | — | Native `gst-trtyolo` (`NvBufSurface`, PGIE / SGIE / Ensemble / SAHI) |
| **Sessions &amp; plugins** | `clone()` instances, per-task plugins | Lightweight sessions on one model, unified plugin across 4 tasks |
| **ABI &amp; TensorRT** | Single source build · TensorRT ≥ 8.6.1 | Stable C11/C++17 ABI zero-recompile swap · TensorRT ≥ 10 |
| **Source &amp; license** | Public source · GPL-3.0 | Closed source · Offline commercial license |

</div>

<p align="center">
  <sub>Pro is now available — <a href="https://afdian.com/a/laugh12321"><strong>Purchase on Afdian →</strong></a> &nbsp;·&nbsp; <a href="mailto:laugh12321@vip.qq.com"><strong>International / Enterprise</strong></a> &nbsp;·&nbsp; <a href="https://trtyolo.laugh12321.cn/pro/">Official Pro page</a> &nbsp;·&nbsp; <a href="benchmarks/README.md"><code>benchmarks/</code></a></sub>
</p>

<br>

---

<div align="center">
  <p>
    Community Edition is licensed under <a href="LICENSE">GPL-3.0</a> · Professional Edition is licensed separately
  </p>
  <p>
    <a href="https://github.com/laugh12321/TensorRT-YOLO">Star</a> ·
    <a href="https://github.com/laugh12321/TensorRT-YOLO/issues">Issues</a> ·
    <a href="https://trtyolo.laugh12321.cn/">Website</a> ·
    <a href="https://afdian.com/a/laugh12321">Get Pro (Afdian)</a>
  </p>
</div>
