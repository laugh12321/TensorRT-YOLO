<div align="center">
  <a href="https://github.com/laugh12321/TensorRT-YOLO">
    <img src="assets/logo.png" alt="TensorRT-YOLO" width="520">
  </a>

  <p>专为 NVIDIA 设备打造的<strong>易用灵活</strong>、<strong>极致高效</strong>的<strong>YOLO系列</strong>推理部署工具。</p>
  <p>集成 TensorRT 插件、CUDA 核函数与 CUDA Graph，支持 C++ / Python，一次 <code>predict()</code> 完成预处理、推理与后处理。</p>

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
    <a href="#性能对比">性能对比</a> ·
    <a href="#核心优势">核心优势</a> ·
    <a href="#使用场景">使用场景</a> ·
    <a href="#架构设计">架构设计</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#生态集成">生态集成</a> ·
    <a href="#社区版与专业版">版本对比</a>
  </p>
  <p><a href="README.md">English</a> · 中文 · <a href="LICENSE">GPL-3.0</a></p>
</div>

<br>

<div align="center">
  <img src="assets/readme/hero.zh.svg" alt="从 ONNX 导出、TensorRT 优化到 C++ / Python 部署的完整流程" width="100%" style="display:block;margin:0 auto;">
</div>

> [!IMPORTANT]
>
> **当前仓库为社区版 6.4，采用 GPL-3.0 许可证。** 社区版推理接口已冻结，不再引入新的运行时架构。
>
> 专业版将独立发布，源码不包含在本仓库中；购买入口尚未开放，详见[社区版与专业版](#社区版与专业版)。

<!-- BENCHMARK:START -->
## 性能对比

在单台机器上以独立进程测量同一份 YOLO11n Detect 权重（FP16、batch 1、640×640）的端到端单帧延迟（预处理 + 推理 + 后处理）。对比各方均走 TensorRT engine（含 Ultralytics 官方 `format="engine"` 导出，而非 `.pt`）。所有数字均可追溯至 `benchmarks/throughput-summary.json`。

<div align="center">
  <img src="assets/readme/benchmark-compare.zh.svg" alt="从 Ultralytics 到专业版双帧的 Detect 吞吐阶梯" width="100%" style="display:block;margin:0 auto;">
</div>

<div align="center">

| 方案 | 版本 / commit | 平均延迟 (ms) | 平均 QPS | 标准差 (ms) | 相对基线 QPS |
|---|---|---|---|---|---|
| Ultralytics（TensorRT engine） | 8.4.239 | 1.51 | 664.0 | 0.051 | 基线 |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.94 | 1064.9 | 0.016 | +60.4% |
| TensorRT-YOLO 社区版 | 6.4 a011c1b5 | 0.86 | 1160.4 | 0.003 | +74.8% |
| TensorRT-YOLO 专业版（双帧） | 6f143c1 | 0.63 | 1586.2 | 0.001 | +138.9% |

</div>

- **测试环境**：RTX 4090（锁频 `SM 2520 / Mem 10501 MHz`）· CUDA 12.6 · TensorRT 10.3.0 · 裸金属 Linux · YOLO11n Detect（FP16，batch 1，640×640）。完整复现脚本与原始数据见 [`benchmarks/`](benchmarks/README.md)。

<details>
<summary><strong>查看完整测试协议与统计口径</strong></summary>

- **构建参数**：统一使用 `trtexec --fp16 --noTF32 --builderOptimizationLevel=5`；Ultralytics 使用官方 `format="engine"` 导出。
- **测量协议**：3000 帧 GPU 预热 + 每进程预热 300 帧，每方案 5 轮 × 1000 帧（独立进程，轮间休眠 10 s）；平均延迟取 5 轮均值，标准差按轮均值计算，平均 QPS = `1000 / 平均延迟`。
- **统计范围**：端到端单帧延迟 = 预处理 + 推理 + 后处理（不含磁盘读图与结果绘制）；所有方案均走 TensorRT engine，而非 PyTorch `.pt`。

</details>
<!-- BENCHMARK:END -->

## 核心优势

优化对象是从图像输入到结果输出的完整链路，而不只是 engine。

- **GPU 前后处理**：CUDA Kernel 完成 LetterBox、SwapRB 与归一化；Detect / Pose / Segment / OBB 使用对应 TensorRT 插件。
- **CUDA Graph**：降低稳定输入形状下的 kernel 提交开销。
- **一套核心，两种接口**：C++ 单头文件 `trtyolo.hpp` 与 pybind11 Python 绑定复用同一套 C++ / CUDA 实现。
- **并发与边缘**：通过 `clone()` 共享引擎创建独立 context（会额外占用显存）；支持 Jetson Zero Copy，并内置吞吐、CPU / GPU 延迟分析。

## 使用场景

<div align="center">
  <img src="assets/readme/use-cases.zh.svg" alt="Python 应用、C++ 服务、视频分析、并发与边缘推理" width="100%" style="display:block;margin:0 auto;">
</div>

- **Python 应用**：输入 NumPy / OpenCV 图像，直接获得 `supervision` 结果。
- **C++ 服务**：用单头接口嵌入现有系统，保持清晰的资源生命周期。
- **视频分析**：接入 VideoPipe，组合检测、追踪与告警。
- **并发与边缘**：多线程共享引擎，或在 Jetson 等 ARM 设备部署。

## 架构设计

<div align="center">
  <img src="assets/readme/architecture.zh.svg" alt="TensorRT-YOLO 的输入、CUDA 预处理、TensorRT 推理、后处理和输出架构" width="100%" style="display:block;margin:0 auto;">
</div>

调用路径为：图像输入 → CUDA 预处理 → TensorRT 推理与插件后处理 → C++ 结构体 / `supervision` 结果。

Python 与 C++ 共用同一套原生核心，任务行为、预处理逻辑和结果结构保持一致。

## 快速开始

依次完成编译、模型导出和第一次推理。

<details>
<summary><strong>1. 编译 TensorRT-YOLO</strong></summary>

依赖：CUDA ≥ 11.0.1、TensorRT ≥ 8.6.1、C++17 编译器、CMake ≥ 3.18；本指南构建 Python 绑定，需要 Python ≥ 3.8，纯 C++ 构建可设置 `BUILD_PYTHON=OFF`。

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

Linux 将 `^` 替换为 `\`。启用 `BUILD_PYTHON=ON` 后，构建并安装 Python wheel：

```bash
pip install --upgrade build
python -m build --wheel
pip install dist/trtyolo-*-py3-none-any.whl
```

将安装目录加入 `CMAKE_PREFIX_PATH`，或把 Windows 下的 `bin` 目录加入 `PATH`。

</details>

<details>
<summary><strong>2. 导出 ONNX 并构建 TensorRT engine</strong></summary>

先使用 Ultralytics 导出 ONNX，再通过 [`trtyolo-export`](https://github.com/laugh12321/trtyolo-export) 调整输出结构并集成所需插件：

```bash
yolo export model=yolo11n.pt format=onnx batch=1
trtyolo-export -i yolo11n.onnx -o yolo11n-trtyolo.onnx -s
trtexec --onnx=yolo11n-trtyolo.onnx --saveEngine=yolo11n.engine --fp16
```

Pose / Segment / OBB 构建 engine 时需要 `custom_plugins`，完整命令见对应任务示例。

</details>

<details>
<summary><strong>3. Python 推理</strong></summary>

```python
import cv2
from trtyolo import TRTYOLO

model = TRTYOLO("yolo11n.engine", task="detect", device=0)
image = cv2.imread("path/to/image.jpg")
result = model.predict(image)
print(result)
```

`task` 必须与导出任务一致。需要性能分析时，初始化传入 `profile=True`，随后调用 `model.profile()`。

</details>

<details>
<summary><strong>4. C++ 推理</strong></summary>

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

分类、分割、姿态和旋转框分别使用 `ClassifyModel`、`SegmentModel`、`PoseModel` 和 `OBBModel`。

</details>

## 生态集成

支持 YOLOv3 至 YOLO26，以及 YOLO-World、YOLOE、YOLO-Master 等变体。完整模型与导出参数以 [`trtyolo-export` 模型支持列表](https://github.com/laugh12321/trtyolo-export/blob/main/README.cn.md#%EF%B8%8F-%E6%A8%A1%E5%9E%8B%E6%94%AF%E6%8C%81%E5%88%97%E8%A1%A8)为准。

<div align="center">

| 集成 | 用途 |
|---|---|
| [trtyolo-export](https://github.com/laugh12321/trtyolo-export) | ONNX 输出适配与插件构建 |
| [Detect](examples/detect/) / [Segment](examples/segment/) / [Classify](examples/classify/) | 检测、分割与分类示例 |
| [Pose](examples/pose/) / [OBB](examples/obb/) | 姿态与旋转框示例 |
| [多线程 / 多进程](examples/mutli_thread/) | 并发推理示例 |
| [VideoPipe](examples/VideoPipe/) | 视频分析管线 |
| [nndeploy](examples/nndeploy/) | 推理工作流集成 |
| [Dockerfile](Dockerfile) | 容器化部署 |

</div>

## 社区版与专业版

社区版 6.4 开源免费，专注稳定的同步推理；专业版面向生产级吞吐与工程部署重写执行路径，提供双帧流水线、多模型 Ensemble、原生 GPU 零拷贝 SAHI、DeepStream 原生插件与稳定 C ABI（闭源发布）。

<div align="center">
  <img src="assets/readme/performance.zh.svg" alt="社区版与专业版 Detect、Segment 吞吐对比" width="100%" style="display:block;margin:0 auto;">
</div>

### 原生 SAHI 大图小目标推理

专业版将高清大图**仅上传显存一次**，由 GPU 原地完成 ROI 切片与预处理，经微批次流水线复用 CUDA Graph 批量推理，并在原生运行时内完成跨片合并（支持 **Detect / Segment / Pose / OBB**）。

<div align="center">
  <img src="assets/readme/sahi-compare.zh.svg" alt="原生 SAHI 端到端延迟对比：专业版 vs Ultralytics + 官方 sahi" width="100%" style="display:block;margin:0 auto;">
</div>

- **精度与口径摘要**：在全量 **VisDrone2019-DET-val**（548 张图、`38,759` GT 框，RTX 4090 锁频）上，专业版 SAHI 取得 **`AP50 = 0.3874–0.3880`**（较全图直推 `0.2262` **`+71.6%`**，高于官方 `sahi` `0.3837`），框匹配率 **`99.7%`**（`mean_iou = 0.9824`）；同 `batch=1` 静态引擎主口径达 **`4.30 ms`（`10.38×`）**，微批次扩展口径达 **`2.70 ms`（`16.57×`）**，C++ 原生入口进一步降至 **`2.42 ms`（`414.1 FPS`，`18.50×`）**。

<details>
<summary><strong>查看 VisDrone2019-DET-val 分分辨率与 C++ 原生入口明细</strong></summary>

切片参数：`slice=640×640`、`overlap=0.2`、`GREEDY_NMM`、`IOS=0.5`、`standard_pred=0`，同权重 `visdrone-yolo11n`，排除磁盘读图与渲染。

<div align="center">

| 方案（口径） | 引擎 / 调度 | `960×540`（121） | `1360×765`（408） | `1920×1080`（19） | **全集（548 张）** | 加速比 |
|---|---|---:|---:|---:|---:|---:|
| Ultralytics TRT Engine + 官方 `sahi` | `static b=1` 逐片串行 | 17.89 ms | 51.68 ms | 64.60 ms | 44.67 ms（22.4 FPS） | 1.00× |
| **专业版 Python SAHI（主口径）** | `static b=1, if=1` | 1.95 ms | 4.91 ms | 6.33 ms | **4.30 ms（232.4 FPS）** | **10.38×** |
| **专业版 Python SAHI（主口径）** | `static b=1, if=2` | 2.19 ms | 5.41 ms | 6.74 ms | **4.74 ms（210.8 FPS）** | **9.41×** |
| **专业版 Python SAHI（微批次）** | `dynamic mb≤4, if=2` | 1.51 ms | 2.99 ms | 3.86 ms | **2.70 ms（371.0 FPS）** | **16.57×** |
| **专业版 C++ SAHI（主口径）** | `static b=1, if=1` | 1.54 ms | 4.70 ms | 5.06 ms | **4.02 ms（249.0 FPS）** | **11.12×** |
| **专业版 C++ SAHI（微批次）** | `dynamic mb≤4, if=2` | **1.04 ms** | **2.82 ms** | **2.56 ms** | **2.42 ms（414.1 FPS）** | **18.50×** |

</div>

</details>

### 能力对比

<div align="center">

| 能力 | 社区版 6.4 | 专业版 |
|---|---|---|
| 执行方式 | 同步 `predict()` | `submit` / `dequeue` 可配置双帧流水线与自动 CUDA Graph |
| 多模型 Ensemble | 不支持 | 单次加载、共享前处理，原生多模型流水编排 |
| 原生 SAHI | 不支持 | 单次上传、GPU ROI 切片、微批次流水线与原生跨片合并 |
| Python 绑定 | 常规 `pybind11` | `nanobind` 零拷贝视图、GPU 零拷贝输入与 GIL 释放真并发 |
| DeepStream 插件 | 不包含 | 原生 `gst-trtyolo` 插件，支持 PGIE / SGIE / Ensemble / SAHI |
| 多会话 | 通过 `clone()` 创建实例 | 在已加载模型上直接开轻量会话 |
| ABI 与部署 | 单一源码构建 | 稳定 C11/C++17 ABI，开发/部署仅换库与许可免重编 |
| TensorRT | ≥ 8.6.1 | ≥ 10 |
| 源码与许可 | 公开源码，GPL-3.0 | 闭源，单独授权 |

</div>

专业版购买入口尚未开放，完整说明见[专业版页面](https://trtyolo.laugh12321.cn/pro/)。
