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
    <a href="#模型与生态">生态集成</a> ·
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

<div align="center">
  <img src="assets/readme/benchmark-compare.zh.gif" alt="三方案端到端延迟与 QPS 对比" width="100%" style="display:block;margin:0 auto;">
</div>

<sub>动图展示；静态版见 <a href="assets/readme/benchmark-compare.zh.png">assets/readme/benchmark-compare.zh.png</a></sub>

在单台机器上以独立进程测量同一份 YOLO11n Detect 权重（FP16、batch 1、640×640）的端到端单帧延迟（预处理 + 推理 + 后处理）。所有数字均由 [`benchmarks/`](benchmarks/README.md) 脚本生成，可追溯至 `benchmarks/results/summary.json`。

<div align="center">

| 方案 | 版本 / commit | 平均延迟 (ms) | 平均 QPS | 标准差 (ms) | 延迟降低幅度 |
|---|---|---|---|---|---|
| Ultralytics | 8.4.220 | 3.21 | 311.6 | 0.015 | 基线 |
| TensorRT-Alpha | v2.0 f7e92a5 | 2.12 | 471.8 | 0.050 | +34.0%（1.51×） |
| TensorRT-YOLO | 6.4 8682096 | 1.69 | 592.8 | 0.004 | +47.4%（1.90×） |

</div>

- **测试条件**：NVIDIA GeForce RTX 2080 Ti, 22527 MiB, SM 7.5；驱动 560.94；CUDA 12.6；TensorRT 10.3.0；Windows 10 19045；YOLO11n Detect，FP16，batch 1，640×640。
- **测量协议**：预热 100 帧后，每方案测 5 轮 × 1000 帧，每轮为独立进程；取 5 轮均值的算术平均，标准差按轮均值计算。
- **统计范围**：端到端单帧延迟 = 预处理 + 推理 + 后处理；不含图片解码与结果绘制；TensorRT-YOLO 使用默认 CUDA Graph 路径。
- 复现脚本、固定输入与原始结果见 [`benchmarks/`](benchmarks/README.md)；结果随硬件、驱动与软件版本变化。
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
<summary><strong>C++ 推理</strong></summary>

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

社区版 6.4 开源免费，专注稳定的同步推理；专业版重写执行路径，提供可配置流水线、多模型 Ensemble 和多会话，源码不公开。

<div align="center">
  <img src="assets/readme/performance.zh.svg" alt="社区版与专业版 Detect、Segment 吞吐对比" width="100%" style="display:block;margin:0 auto;">
</div>

**测试条件**：RTX 3080、YOLO11n FP16、batch=1、640×640 C++ 测试；warmup 100 次、iterations 1000、每组 3 次取墙钟吞吐中位数，CUDA Graph 开启。

<div align="center">

| 任务 | 社区版（同步） | 专业版（同步） | 专业版（双帧流水线） | 提升 |
|---|---:|---:|---:|---:|
| Detect | 877.7 qps（1.139 ms） | **1022.9 qps（0.978 ms）** | **1107.5 qps（0.903 ms）** | **+26.2%** |
| Segment | 273.1 qps（3.661 ms） | **321.5 qps（3.111 ms）** | **328.1 qps（3.048 ms）** | **+20.1%** |

</div>

<div align="center">

| 能力 | 社区版 6.4 | 专业版 |
|---|---|---|
| 执行方式 | 同步 `predict()` | `submit` / `dequeue`，可配置流水线深度 |
| 多模型 Ensemble | 不支持 | 支持，多个模型共享前处理 |
| 多会话 | 通过 `clone()` 创建实例 | 在已加载模型上直接开会话 |
| TensorRT | ≥ 8.6.1 | ≥ 10 |
| 源码与许可 | 公开源码，GPL-3.0 | 闭源，单独授权 |

</div>

> [!NOTE]
>
> 提升为社区版同步推理到专业版双帧流水线的墙钟吞吐变化，仅覆盖 Detect / Segment；性能会随硬件、驱动、TensorRT 版本与输入尺寸变化。

专业版购买入口尚未开放，完整说明见[专业版页面](https://trtyolo.laugh12321.cn/pro/)。
