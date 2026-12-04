# YOLO11n 部署基准测试

[English](README.md) · 中文

在相同模型、权重与 GPU 上，对三条 TensorRT 部署路径做端到端对比。留存结果可追溯至
`raw/*.json`、`logs/*.log` 与 `throughput-summary.json`。

## 方案

| 方案 | 被测路径 |
|---|---|
| Ultralytics | 官方 `YOLO(...).export(format="engine")` + `YOLO(engine).predict()` Python 流水线 |
| TensorRT-Alpha | `IModel` C++ API（`yolov11` 检测器），原始 ONNX，未嵌入 NMS |
| TensorRT-YOLO | 社区版 6.4 C++ `predict()` 基准，默认 CUDA Graph 路径 |
| TensorRT-YOLO Pro | 专业版 `d4f3e97`，同步（in-flight 1）与双帧（in-flight 2）；详见报告 |

留存跑次使用 YOLO11n Detect 与 Segment，FP16，静态 batch 1，640×640，
dummy 输入填充值为 114。专业版结果已写入 `throughput-summary.json` 与下方表格。

## 环境（本跑次锁定）

| 项目 | 取值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080（10240 MiB），SM 8.6 |
| 时钟 | SM 1965 MHz（未锁定），显存 9701 MHz |
| OS | Linux 容器（`/workspace` 挂载自 `D:\`） |
| CUDA Toolkit | 12.6.20 |
| TensorRT | 10.3.0 |
| Ultralytics | 8.4.220 |
| TensorRT-Alpha | commit `f7e92a58` |
| TensorRT-YOLO | 社区版 6.4，commit `a011c1b5` |
| TensorRT-YOLO Pro | commit `d4f3e97` |

跑次在独立的 TensorRT-YOLO-Pro 工程中执行。本目录保留原始测量、日志与汇总，
但不包含 engine 资源或 Markdown 报告。

## 固定输入

留存跑次使用 640×640 BGR dummy 输入，填充值为 114。图片解码不在测量范围内。

## 导出与构建命令

权重 → ONNX（TensorRT-Alpha 与 TensorRT-YOLO 共用）：

```bash
yolo export model=benchmarks/weights/yolo11n.pt format=onnx imgsz=640 batch=1 \
  opset=17 simplify=True dynamic=False
```

Ultralytics engine（官方导出器）：

```python
YOLO("benchmarks/weights/yolo11n.pt").export(
    format="engine", imgsz=640, batch=1, half=True, dynamic=False, device=0)
```

TensorRT-Alpha engine（按其 `configs/yolov11.ini` 指引）：

```bash
trtexec --onnx=yolo11n.onnx --saveEngine=yolo11n.engine \
  --fp16 --noTF32 --builderOptimizationLevel=5 --tacticSources=-CUDNN,+CUBLAS_LT
```

TensorRT-YOLO engine（按社区版快速开始）：

```bash
trtyolo-export -i yolo11n.onnx -o yolo11n-trtyolo.onnx \
  --conf-thres 0.25 --iou-thres 0.7 --max-dets 300 -s
trtexec --onnx=yolo11n-trtyolo.onnx --saveEngine=yolo11n.engine \
  --fp16 --noTF32 --builderOptimizationLevel=5 --tacticSources=-CUDNN,+CUBLAS_LT \
  --setPluginsToSerialize
```

说明：

- Ultralytics 使用官方 engine 导出器作为参考，不与三方共用构建参数。
- 专业版使用 `--staticPlugins`，不把插件序列化进 engine；社区版使用
  `--setPluginsToSerialize`。
- Alpha Segment 将 NMS 与 mask 解码留在 engine 外，且 ONNX 来源不同，因此其
  Segment 结果不是同资产 A/B 对比。

## 一致性门禁

未跑精度门禁。报告已记录该限制；早期基于图片的一致性产物未予保留。

## 测量协议

- 每轮每个方案在独立 OS 进程中运行。
- 预热：100 帧，丢弃。
- 5 轮 × 1000 帧，轮间间隔 10 秒。固定顺序：社区版、专业版 in-flight 1、
  专业版 in-flight 2、Alpha、Ultralytics。
- 端到端延迟为单次推理 / API 周期的墙钟时间。包含预处理、engine 推理与后处理；
  不含图片解码与绘制。
- 单轮结果 = 1000 帧算术平均。最终结果 = 5 个轮均值的算术平均；SD / 最小 /
  最大按 5 个轮均值计算。
- 最终 QPS 为五轮 QPS 的算术平均。
- Detect 表中的提升相对 Ultralytics 基线。
- 计时边界不同：Python Ultralytics 路径包含解释器与 PyTorch tensor 开销，
  因此跨方案延迟是趋势对比。
- 本跑次未做阶段归因测量。

## 目录结构

```
benchmarks/
  throughput-summary.json  每轮 QPS / 帧耗时、均值、SD 与 CV
  results-detect.txt      Detect 轮次记录
  results-segment.txt     Segment 轮次记录
  raw/*.json              50 个主结果 + 20 个完整明细的每轮 JSON
  logs/*.log              50 个每轮日志
  scripts/generate_visuals.py  双语 README 图表渲染脚本
```

## 可视化

从留存汇总重新生成 Detect SVG 图表与 JSON 快照：

```bash
python benchmarks/scripts/generate_visuals.py
```

`generate_visuals.py` 会写出 README 使用的 Detect 阶梯 SVG
（Ultralytics → Alpha → 社区版 → 专业版双帧），并保留社区版 → 专业版
Detect/Segment 图表供后续使用。本跑次未测量阶段耗时。

## 结果

<!-- BENCH-RESULTS:START -->
### Detect

| 方案 | 版本 / commit | 均值 (ms) | 标准差 (ms) | 最小 (ms) | 最大 (ms) | 平均 QPS | 延迟提升 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics | 8.4.220 | 1.949 | 0.057 | 1.879 | 2.025 | 513.6 | 基线 |
| TensorRT-Alpha | v2.0 f7e92a5 | 1.907 | 0.129 | 1.726 | 2.123 | 526.6 | +2.1% |
| TensorRT-YOLO | 6.4 a011c1b5 | 1.065 | 0.027 | 1.030 | 1.093 | 939.5 | +45.3% |
| TensorRT-YOLO Pro（同步） | d4f3e97 | 0.964 | 0.012 | 0.953 | 0.986 | 1037.8 | +50.5% |
| TensorRT-YOLO Pro（双帧） | d4f3e97 | 0.902 | 0.015 | 0.887 | 0.927 | 1108.7 | +53.7% |

### Segment

| 方案 | 版本 / commit | 均值 (ms) | 标准差 (ms) | 最小 (ms) | 最大 (ms) | 平均 QPS | 延迟提升 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics | 8.4.220 | 5.879 | 0.055 | 5.781 | 5.945 | 170.1 | 基线 |
| TensorRT-YOLO | 6.4 a011c1b5 | 3.819 | 0.049 | 3.750 | 3.879 | 261.9 | +35.0% |
| TensorRT-YOLO Pro（同步） | d4f3e97 | 3.240 | 0.027 | 3.206 | 3.281 | 308.7 | +44.9% |
| TensorRT-YOLO Pro（双帧） | d4f3e97 | 3.142 | 0.026 | 3.110 | 3.176 | 318.3 | +46.6% |
| TensorRT-Alpha | v2.0 f7e92a5 | 2.335 | 0.073 | 2.247 | 2.464 | 428.6 | +60.3% |

平均延迟为各轮均值的算术平均；标准差、最小与最大按这些轮均值计算。原始每轮数据见
`raw/`、`logs/` 与 `results-*.txt`。
<!-- BENCH-RESULTS:END -->

权威数字见 `throughput-summary.json`。

## 注意事项

- 四套 harness 的计时边界不完全相同。跨方案延迟是趋势对比，不是严格同边界测量。
- 容器未能锁定时钟；绝对值不宜与锁频跑次直接对比。
- Alpha Detect 各轮 QPS 在 471.14～579.22 之间波动（约 23%）；宜引用均值而非单轮。
- Alpha Segment 未嵌入 NMS，且 ONNX 来源不同，其领先不能归因于运行时库变更。
- 本轮未跑精度门禁。
- 结果随 GPU、驱动、CUDA、TensorRT 版本、时钟与输入尺寸而变化。
