<div align="center">
  <a href="https://github.com/laugh12321/TensorRT-YOLO">
    <img src="assets/logo.png" alt="TensorRT-YOLO" width="520">
  </a>

  <p><strong>Easier</strong> and <strong>faster YOLO-series inference</strong> deployment for NVIDIA devices.</p>
  <p>Integrates TensorRT plugins, CUDA kernels, and CUDA Graph, supports C++ / Python, and uses a single <code>predict()</code> call for preprocessing, inference, and post-processing.</p>

  <p>
    <a href="https://github.com/laugh12321/TensorRT-YOLO/releases"><img src="https://img.shields.io/github/v/release/laugh12321/TensorRT-YOLO?style=flat-square&color=0074d8&logo=github&label=release" alt="Latest release"></a>
    <a href="https://github.com/laugh12321/TensorRT-YOLO"><img src="https://img.shields.io/github/stars/laugh12321/TensorRT-YOLO?style=flat-square&color=B88718&logo=github&label=stars" alt="GitHub stars"></a>
    <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++17">
    <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.8+">
    <img src="https://img.shields.io/badge/NVIDIA-TensorRT-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA TensorRT">
    <img src="https://img.shields.io/badge/Linux-Windows-2496ED?style=flat-square&logo=linux&logoColor=white" alt="Linux and Windows">
    <img src="https://img.shields.io/badge/Architecture-x86__64%20%7C%20ARM-64748B?style=flat-square" alt="x86_64 and ARM">
  </p>

  <p>
    <a href="https://hellogithub.com/repository/942570b550824b1b9397e4291da3d17c" target="_blank" rel="noopener noreferrer"><img src="https://api.hellogithub.com/v1/widgets/recommend.svg?rid=942570b550824b1b9397e4291da3d17c&claim_uid=2AGzE4dsO8ZUD9R&theme=neutral" alt="Featured by HelloGitHub" width="250" height="54"></a>
    <a href="https://trendshift.io/repositories/16600?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-16600" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/16600/daily?language=C%2B%2B" alt="laugh12321%2FTensorRT-YOLO | Trendshift" width="250" height="55"/></a>
  </p>

  <p>
    <a href="#key-advantages">Key advantages</a> ·
    <a href="#use-cases">Use cases</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#models-and-ecosystem">Ecosystem</a> ·
    <a href="#community-vs-professional-edition">Editions</a>
  </p>
  <p>English · <a href="README.cn.md">中文</a> · <a href="LICENSE">GPL-3.0</a></p>
</div>

<br>

<div align="center">
  <img src="assets/readme/hero.en.svg" alt="The complete workflow from ONNX export and TensorRT optimization to C++ and Python deployment" width="100%" style="display:block;margin:0 auto;">
</div>

> [!IMPORTANT]
>
> **This repository is Community Edition 6.4, licensed under GPL-3.0.** The Community inference API is frozen and will not receive a new runtime architecture.
>
> Professional Edition will be released separately, and its source is not included here. Purchasing is not open yet; see [Community vs Professional Edition](#community-vs-professional-edition).

## Key advantages

The optimization target is the complete path from image input to result output, not just the engine.

- **GPU pre- and post-processing**: CUDA kernels handle LetterBox, SwapRB, and normalization; Detect / Pose / Segment / OBB use dedicated TensorRT plugins.
- **CUDA Graph**: reduces kernel-launch overhead for stable input shapes.
- **One core, two interfaces**: the single-header C++ API and pybind11 Python bindings share the same C++ / CUDA implementation.
- **Concurrency and edge**: use `clone()` for independent contexts over a shared engine (with additional GPU memory usage), with Jetson Zero Copy and built-in throughput, CPU / GPU latency profiling.

## Use cases

<div align="center">
  <img src="assets/readme/use-cases.en.svg" alt="Python applications, C++ services, video analytics, concurrent and edge inference" width="100%" style="display:block;margin:0 auto;">
</div>

- **Python applications**: feed NumPy / OpenCV images and receive `supervision` results directly.
- **C++ services**: embed the single-header API with explicit resource lifecycles.
- **Video analytics**: integrate VideoPipe for detection, tracking, and alerting pipelines.
- **Concurrent and edge inference**: share an engine across threads, or deploy on Jetson and other ARM devices.

## Architecture

<div align="center">
  <img src="assets/readme/architecture.en.svg" alt="TensorRT-YOLO architecture from inputs through CUDA preprocessing, TensorRT inference, post-processing, and outputs" width="100%" style="display:block;margin:0 auto;">
</div>

The call path is: image input → CUDA preprocessing → TensorRT inference and plugin post-processing → C++ structs / `supervision` results.

Python and C++ share the same native core, keeping task behavior, preprocessing, and result structures consistent.

## Quick start

Build the library, export a model, and run your first inference.

<details>
<summary><strong>1. Build TensorRT-YOLO</strong></summary>

Requirements: CUDA ≥ 11.0.1, TensorRT ≥ 8.6.1, a C++17 compiler, and CMake ≥ 3.18. This guide builds the Python bindings and requires Python ≥ 3.8; use `BUILD_PYTHON=OFF` for a C++-only build.

```bash
git clone https://github.com/laugh12321/TensorRT-YOLO.git
cd TensorRT-YOLO

pip install "pybind11[global]"
cmake -S . -B build ^
  -D TRT_PATH=/your/tensorrt/dir ^
  -D BUILD_PYTHON=ON ^
  -D CMAKE_INSTALL_PREFIX=/your/tensorrt-yolo/install/dir
cmake --build build --config Release --parallel --target install
```

On Linux, replace `^` with `\`. After building with `BUILD_PYTHON=ON`, build and install the Python wheel:

```bash
pip install --upgrade build
python -m build --wheel
pip install dist/trtyolo-*-py3-none-any.whl
```

Add the installation prefix to `CMAKE_PREFIX_PATH`, or add the Windows `bin` directory to `PATH`.

</details>

<details>
<summary><strong>2. Export ONNX and build a TensorRT engine</strong></summary>

Export ONNX with Ultralytics, then use [`trtyolo-export`](https://github.com/laugh12321/trtyolo-export) to adapt the outputs and integrate the required plugins:

```bash
yolo export model=yolo11n.pt format=onnx batch=1
trtyolo-export -i yolo11n.onnx -o yolo11n-trtyolo.onnx -s
trtexec --onnx=yolo11n-trtyolo.onnx --saveEngine=yolo11n.engine --fp16
```

Pose / Segment / OBB engines require `custom_plugins`; see the corresponding task examples for full commands.

</details>

<details>
<summary><strong>3. Python inference</strong></summary>

```python
import cv2
from trtyolo import TRTYOLO

model = TRTYOLO("yolo11n.engine", task="detect", device=0)
image = cv2.imread("path/to/image.jpg")
result = model.predict(image)
print(result)
```

`task` must match the exported task. For profiling, initialize with `profile=True` and call `model.profile()`.

</details>

<details>
<summary><strong>C++ inference</strong></summary>

```cpp
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>
#include "trtyolo.hpp"

int main() {
    trtyolo::InferOption option;
    option.enableSwapRB();
    auto detector = std::make_unique<trtyolo::DetectModel>(
        "yolo11n.engine", option);

    cv::Mat image = cv2::imread("path/to/image.jpg");
    trtyolo::Image input(image.data, image.cols, image.rows);
    trtyolo::DetectRes result = detector->predict(input);
    std::cout << result << '\n';
    return 0;
}
```

Use `ClassifyModel`, `SegmentModel`, `PoseModel`, and `OBBModel` for classification, segmentation, pose, and oriented object detection.

</details>

## Models and ecosystem

Supports YOLOv3 through YOLO26, plus YOLO-World, YOLOE, YOLO-Master, and other variants. See the [`trtyolo-export` model support list](https://github.com/laugh12321/trtyolo-export/blob/main/README.md#%EF%B8%8F-model-support-list) for the authoritative model and export matrix.

<div align="center">

| Integration | Purpose |
|---|---|
| [trtyolo-export](https://github.com/laugh12321/trtyolo-export) | ONNX output adaptation and plugin builds |
| [Detect](examples/detect/) / [Segment](examples/segment/) / [Classify](examples/classify/) | Detection, segmentation, and classification examples |
| [Pose](examples/pose/) / [OBB](examples/obb/) | Pose and oriented object detection examples |
| [Multithreading / multiprocessing](examples/mutli_thread/) | Concurrent inference examples |
| [VideoPipe](examples/VideoPipe/) | Video analytics pipelines |
| [nndeploy](examples/nndeploy/) | Inference workflow integration |
| [Dockerfile](Dockerfile) | Containerized deployment |

</div>

## Community vs Professional Edition

Community Edition 6.4 is free and open source, focused on stable synchronous inference. Professional Edition rewrites the execution path with configurable pipelines, multi-model Ensemble, and multiple sessions; its source is not public.

<div align="center">
  <img src="assets/readme/performance.en.svg" alt="Community and Professional Edition throughput for Detect and Segment" width="100%" style="display:block;margin:0 auto;">
</div>

**Test setup**: RTX 3080, YOLO11n FP16, batch=1, 640×640 C++ benchmark; warmup=100, iterations=1000, median of 3 wall-clock runs, CUDA Graph enabled.

<div align="center">

| Task | Community (sync) | Professional (sync) | Professional (dual-frame) | Gain |
|---|---:|---:|---:|---:|
| Detect | 877.7 qps (1.139 ms) | **1022.9 qps (0.978 ms)** | **1107.5 qps (0.903 ms)** | **+26.2%** |
| Segment | 273.1 qps (3.661 ms) | **321.5 qps (3.111 ms)** | **328.1 qps (3.048 ms)** | **+20.1%** |

</div>

<div align="center">

| Capability | Community 6.4 | Professional |
|---|---|---|
| Execution | Synchronous `predict()` | `submit` / `dequeue` with configurable pipeline depth |
| Multi-model Ensemble | Not supported | Multiple models with shared preprocessing |
| Multiple sessions | Create instances with `clone()` | Open sessions directly on a loaded model |
| TensorRT | ≥ 8.6.1 | ≥ 10 |
| Source and license | Public source, GPL-3.0 | Closed source, separately licensed |

</div>

> [!NOTE]
>
> Gain compares synchronous Community inference with the Professional dual-frame pipeline and covers Detect / Segment only. Results vary with GPU, driver, TensorRT version, and input dimensions.

Professional purchasing is not open yet. See the [Professional page](https://trtyolo.laugh12321.cn/pro/) for full details.
