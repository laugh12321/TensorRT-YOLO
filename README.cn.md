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
    <a href="https://trtyolo.laugh12321.cn/"><strong>官方网站</strong></a> ·
    <a href="https://trtyolo.laugh12321.cn/models/">模型支持</a> ·
    <a href="https://trtyolo.laugh12321.cn/pro/">专业版</a> ·
    <a href="https://trtyolo.laugh12321.cn/docs/">文档</a> ·
    <a href="#性能基准">性能基准</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="README.md">English</a>
  </p>
</div>

<div align="center">
  <img src="assets/readme/hero.zh.svg" alt="TensorRT-YOLO：灵活易用 · 极致高效 · 专为 NVIDIA 打造的 YOLO 推理部署工具" width="100%">
</div>

<br>

> [!IMPORTANT]
>
> **当前仓库为社区版（GPL-3.0 许可证）。** 社区版推理接口已冻结，不再引入新的运行时架构。
> **TensorRT-YOLO 专业版**现已正式发售（[爱发电电铺选购](https://afdian.com/a/laugh12321) · [商务/海外邮箱](mailto:laugh12321@vip.qq.com)），详见[社区版与专业版](#社区版与专业版)或[官网专业版页面](https://trtyolo.laugh12321.cn/pro/)。

<br>

## 核心特性

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top">
      <strong>GPU 全程前后处理与像素级对齐</strong><br>
      <sub>CUDA Kernel 精确复刻 LetterBox、SwapRB 与归一化（绝大多数场景与 Ultralytics 像素误差为 0），支持自定义归一化、边界填充与带间距（Pitch）图像；Detect / Pose / Segment / OBB 集成专属 TensorRT 插件加速后处理。</sub>
    </td>
    <td width="50%" valign="top">
      <strong>CUDA Graph 与高并发边缘优化</strong><br>
      <sub>以 CUDA Graph 压缩稳定输入形状下的 kernel 发射开销；支持通过 <code>clone()</code> 共享引擎实现多 Context 并发、Jetson Zero Copy 显存零拷贝，并内置 CPU / GPU 耗时与吞吐分析。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>单头零依赖，C++ / Python 一套核心</strong><br>
      <sub>C++ 仅引单头文件 <code>trtyolo.hpp</code>，零第三方依赖（调用侧免直接链接 CUDA 与 TensorRT）；Python 与 C++ 共享同一套原生核心，一次 <code>predict()</code> 直出结构体或 <code>supervision</code> 结果。</sub>
    </td>
    <td width="50%" valign="top">
      <strong>全系 YOLO 家族与跨平台部署</strong><br>
      <sub>覆盖 YOLOv3 至 YOLO26 及 YOLO-World、YOLOE、YOLO-Master，支持 Detect / Segment / Classify / Pose / OBB 五大任务；兼容 Linux / Windows、x86_64 / ARM、TensorRT 8.6.1–10.x 与 Docker 部署。</sub>
    </td>
  </tr>
</table>
</div>

<p align="center">
  <sub><code>图像输入</code> &nbsp;→&nbsp; <code>CUDA 预处理</code> &nbsp;→&nbsp; <code>TensorRT 引擎 &amp; 插件后处理</code> &nbsp;→&nbsp; <code>C++ 结构体 / supervision</code></sub>
</p>

<br>

<!-- BENCHMARK:START -->
## 性能基准

在同一份 `YOLO11n Detect` 权重（`FP16`、`batch=1`、`640×640`）上实测端到端单帧延迟（预处理 + 推理 + 后处理，不含磁盘解码与渲染）。各方均运行 **TensorRT engine**（含 Ultralytics 官方 `format="engine"` 导出，非 PyTorch `.pt`）。

<div align="center">
  <img src="assets/readme/benchmark-compare.zh.svg" alt="从 Ultralytics 到专业版的 Detect 吞吐阶梯" width="100%">
</div>

<p align="center">
  <sub>RTX 4090 锁频（<code>SM 2520 / Mem 10501 MHz</code>）· CUDA 12.6 · TensorRT 10.3.0 · 5 轮 × 1000 帧独立进程 · <a href="benchmarks/README.cn.md">完整报告、精度门禁与原始日志 →</a></sub>
</p>

<details>
<summary>查看数值明细表与测试协议</summary>

<br>

<div align="center">

| 方案 | 版本 / commit | 平均延迟 (ms) | 平均 QPS | 标准差 (ms) | 相对基线 |
|---|---|---:|---:|---:|---:|
| Ultralytics（TensorRT engine） | 8.4.239 | 1.51 | 664.0 | 0.051 | 基线 |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.93 | 1080.8 | 0.029 | +62.8% |
| **TensorRT-YOLO 社区版** | 6.4 a011c1b5 | **0.85** | **1170.1** | **0.003** | **+76.2%** |
| **TensorRT-YOLO 专业版** | 4cd8b75 | **0.62** | **1612.1** | **0.001** | **+142.8%** |

</div>

- **测量协议**：3000 帧 GPU 预热 + 每进程预热 300 帧，每方案 5 轮 × 1000 帧（独立进程，轮间休眠 10 s）；`平均 QPS = 1000 / 平均延迟`。
- **数据溯源**：[`benchmarks/throughput-summary.json`](benchmarks/throughput-summary.json)（Segment 吞吐、COCO128 / COCO128-seg 精度门禁、VisDrone SAHI、Ensemble 与 Python 绑定实测均归档于 [`benchmarks/`](benchmarks/README.cn.md)）。

</details>
<!-- BENCHMARK:END -->

<br>

## 快速开始

使用 [`trtyolo-export`](https://github.com/laugh12321/trtyolo-export) 转换 ONNX 并经 `trtexec` 编译引擎，即可通过极简接口一键推理。完整编译与任务示例见[社区文档](https://trtyolo.laugh12321.cn/docs/)。

```bash
# 1. 导出 ONNX 并构建 FP16 TensorRT Engine
pip install trtyolo-export
yolo export model=models/yolo11n.pt format=onnx batch=1
trtyolo-export -i models/yolo11n.onnx -o models/yolo11n-trtyolo.onnx -s
trtexec --onnx=models/yolo11n-trtyolo.onnx --saveEngine=models/yolo11n-with-plugin.engine --fp16
```

```python
# 2. Python 一次 predict() 直出 supervision 结构化结果
import cv2
import supervision as sv
from trtyolo import TRTYOLO

model = TRTYOLO("yolo11n-with-plugin.engine", task="detect", swap_rb=True)
image = cv2.imread("test_image.jpg")
result = model.predict(image)

annotated = sv.BoxAnnotator().annotate(scene=image.copy(), detections=result)
```

<details>
<summary><strong>C++ 单头文件推理示例（<code>trtyolo.hpp</code>）</strong></summary>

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

分类、分割、姿态和旋转框分别使用 `ClassifyModel`、`SegmentModel`、`PoseModel` 和 `OBBModel`。

</details>

<details>
<summary><strong>从源码编译安装（CMake + Python Wheel）</strong></summary>

依赖：CUDA ≥ 11.0.1、TensorRT ≥ 8.6.1、C++17 编译器、CMake ≥ 3.18；构建 Python 绑定需 Python ≥ 3.8（纯 C++ 可传 `-D BUILD_PYTHON=OFF`）。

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

Windows PowerShell / CMD 请将 `\` 替换为 `` ` `` 或 `^`，并将安装目录加入 `CMAKE_PREFIX_PATH`（`bin` 目录加入 `PATH`）。启用 `BUILD_PYTHON=ON` 后安装 Python 包：

```bash
pip install --upgrade build
python -m build --wheel
pip install dist/trtyolo-*-py3-none-any.whl
```

Pose / Segment / OBB 构建 engine 时需要 `custom_plugins`，完整命令见[社区文档](https://trtyolo.laugh12321.cn/docs/)。

</details>

<br>

## 模型支持与生态

支持 **14 个 YOLO 家族**（YOLOv3 – YOLO26、YOLO-World、YOLOE、YOLO-Master）覆盖 `Detect` · `Segment` · `Classify` · `Pose` · `OBB` 五大任务。完整 **21 路仓库导出矩阵**见[官网模型支持页](https://trtyolo.laugh12321.cn/models/)或 [`trtyolo-export`](https://github.com/laugh12321/trtyolo-export/blob/main/README.cn.md#%EF%B8%8F-%E6%A8%A1%E5%9E%8B%E6%94%AF%E6%8C%81%E5%88%97%E8%A1%A8)。

<div align="center">

| 生态与示例 | 用途 |
|---|---|
| [trtyolo-export](https://github.com/laugh12321/trtyolo-export) | ONNX 输出结构适配与插件注入 |
| [Detect](examples/detect/) · [Segment](examples/segment/) · [Classify](examples/classify/) · [Pose](examples/pose/) · [OBB](examples/obb/) | 五大视觉任务 C++ / Python 完整示例 |
| [多线程 / 多进程](examples/mutli_thread/) | 共享引擎并发推理示例 |
| [VideoPipe](examples/VideoPipe/) · [nndeploy](examples/nndeploy/) | 视频分析管线与推理工作流集成 |
| [Dockerfile](Dockerfile) | 容器化一键部署 |

</div>

<br>

## 社区版与专业版

社区版开源免费，专注稳定的同步推理；**专业版**面向生产级吞吐、高分辨率小目标、多模型视频流与离线商业交付重写核心运行时（TensorRT ≥ 10）。

<div align="center">
  <img src="assets/readme/performance.zh.svg" alt="社区版与专业版 Detect、Segment 吞吐对比" width="100%">
</div>

<br>

<div align="center">
  <img src="assets/readme/sahi-compare.zh.svg" alt="原生 SAHI 端到端延迟对比：专业版 vs Ultralytics + 官方 sahi" width="100%">
</div>

<p align="center">
  <sub>高清大图仅上传显存一次，GPU 原地切片并原生跨片合并（覆盖 Detect / Segment / Pose / OBB）· VisDrone2019-DET-val 全集 <strong>AP50 +71.6%</strong>（较全图直推），C++ 原生提速达 <strong>18.50×</strong></sub>
</p>

<br>

<div align="center">

| 能力维度 | 社区版 | 专业版 |
|---|---|---|
| **执行模型** | 同步 `predict()` | 异步流水线 `submit` / `dequeue` + 自动稳态 CUDA Graph |
| **单卡吞吐** | Detect `1170.1 QPS` · Segment `382.5 QPS` | Detect **`1612.1 QPS`（+37.8%）** · Segment **`1406.9 QPS`（+267.8% / 3.68×）** |
| **多模型 Ensemble** | — | 单次加载共享前处理，`Detect ×2` 达 **`1479.5 QPS`**，`Detect + Segment` 达 **`1275.2 QPS`** |
| **原生 GPU SAHI** | — | 单次上传 GPU 切片与合并，**`10.38× – 18.50×`** 提速 |
| **Python 绑定** | `pybind11`（主机拷贝、持有 GIL） | `nanobind` 零拷贝视图、显存直入 **`1888.2 / 1612.8 QPS`**、2 线程 **`1.99× / 5.28×`** |
| **DeepStream 插件** | — | 原生 `gst-trtyolo`（`NvBufSurface`，PGIE / SGIE / Ensemble / SAHI） |
| **多会话与插件** | `clone()` 复制实例，按任务拆插件 | 同模型开轻量会话，一套插件覆盖四任务 |
| **ABI 与 TensorRT** | 单一源码构建 · TensorRT ≥ 8.6.1 | 稳定 C11/C++17 ABI 免重编切换 · TensorRT ≥ 10 |
| **源码与许可** | 公开源码 · GPL-3.0 | 闭源 · 商用离线授权 |

</div>

<p align="center">
  <sub>专业版现已正式发售：<a href="https://afdian.com/a/laugh12321"><strong>前往爱发电电铺选购 →</strong></a> &nbsp;·&nbsp; <a href="https://github.com/laugh12321/TensorRT-YOLO/releases">下载 dev 开发包</a> &nbsp;·&nbsp; <a href="https://trtyolo.laugh12321.cn/pro/">官网专业版页面</a> &nbsp;·&nbsp; <a href="benchmarks/README.cn.md"><code>benchmarks/</code></a></sub>
</p>

<br>

---

<div align="center">
  <p>
    社区版采用 <a href="LICENSE">GPL-3.0</a> 开源 · 专业版单独授权
  </p>
  <p>
    <a href="https://github.com/laugh12321/TensorRT-YOLO">Star</a> ·
    <a href="https://github.com/laugh12321/TensorRT-YOLO/issues">Issues</a> ·
    <a href="https://trtyolo.laugh12321.cn/">官方网站</a> ·
    <a href="https://afdian.com/a/laugh12321">爱发电电铺</a>
  </p>
</div>
