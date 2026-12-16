# YOLO11n 部署与 SAHI 基准测试

[English](README.md) · 中文

在相同模型、权重与 GPU 上，对各 TensorRT 部署路径做端到端性能对比，同时留存本次
RTX 4090 锁频跑次的精度一致性门禁与 VisDrone2019-DET-val SAHI 实测结果。根 README
中的所有数值均可溯源至 `throughput-summary.json`、`accuracy-summary.json`、
`sahi-summary.json` 与 `logs/{detect,segment}/`。

## 方案

| 方案 | 被测路径 |
|---|---|
| Ultralytics | 官方 `YOLO(...).export(format="engine")` + `YOLO(engine).predict()` Python 流水线 |
| TensorRT-Alpha | `IModel` C++ API（`yolov11` 检测器），原始 ONNX，未嵌入 NMS |
| TensorRT-YOLO 社区版 | 社区版 6.4（`a011c1b5`）C++ `predict()` 基准 |
| TensorRT-YOLO 专业版 | 专业版（`6f143c1`），同步（`in-flight 1`）与双帧（`in-flight 2`），开启 CUDA Graph |

吞吐基准使用 YOLO11n Detect 与 Segment，FP16，静态 batch 1，640×640，dummy BGR
输入填充值为 114。精度门禁覆盖 COCO128、COCO128-seg 与 FP32 黄金样本；SAHI 基准在
完整 VisDrone2019-DET-val 验证集（548 张图，38,759 个 GT 框）上执行。

## 环境（本跑次锁定）

| 项目 | 取值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（24564 MiB），SM 8.9 |
| 时钟 | 锁定 `SM 2520 MHz` / `Mem 10501 MHz`（每轮前后由 `*-gpu-{before,after}.csv` 校验） |
| OS | 物理机 Linux |
| CUDA Runtime / Driver | 12.6 / 12.8 |
| TensorRT | 10.3.0 |
| Ultralytics | 8.4.239 |
| TensorRT-Alpha | v2.0，commit `f7e92a5` |
| TensorRT-YOLO 社区版 | 6.4，commit `a011c1b5` |
| TensorRT-YOLO 专业版 | commit `6f143c1` |

本跑次在独立的 TensorRT-YOLO-Pro 工程中于物理机 Linux 上执行（`release-4090-20261215`）。
本目录保留脱敏后的每轮原始日志（宿主机路径前缀统一替换为 `<workspace>`）、每轮 GPU
遥测 CSV 与结构化汇总 JSON，不包含 engine 二进制文件或大体积逐帧预测输出。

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

- Ultralytics 使用官方 `format="engine"` 导出器作为参考路径，不与上述 `trtexec`
  构建参数共用。
- 专业版使用 `--staticPlugins`，不把插件序列化进 engine；社区版使用
  `--setPluginsToSerialize`。
- Alpha Segment 将 NMS 与 mask 解码留在 engine 外，且 ONNX 来源不同，因此其
  Segment 延迟不属于同资产 A/B 对比。

## 测量协议

- **预热**：矩阵开始前 3000 帧 GPU 预热；每个进程内再丢弃 300 帧 warmup。
- **轮次**：每方案 5 轮 × 1000 帧，每轮独立 OS 进程、轮转执行顺序，轮间冷却 10 秒。
- **范围**：端到端单帧墙钟延迟 = 预处理 + 推理 + 后处理（不含磁盘图片解码与绘制）。
- **统计口径**：单轮延迟 = 1000 帧算术平均；最终均值 = 5 个轮均值的算术平均；SD /
  最小 / 最大按 5 个轮均值计算；`平均 QPS = 1000 / 均值 (ms)`。
- **基线**：`相对基线 QPS` 以 Ultralytics TensorRT engine 为基线计算。
- **计时边界**：Python Ultralytics 路径包含解释器与 PyTorch tensor 开销，跨方案延迟为
  趋势对比。

## 目录结构

```text
benchmarks/
  README.md / README.cn.md        本说明文档（英 / 中）
  throughput-summary.json         Detect & Segment 每轮指标、均值、SD、CV 与平均 QPS
  accuracy-summary.json           COCO128 / COCO128-seg AP 与 FP32 黄金样本 / 预处理对齐门禁
  sahi-summary.json               VisDrone2019-DET-val SAHI 分分辨率延迟、AP 与框匹配汇总
  logs/detect/*.{log,csv}         25 份每轮日志（内嵌完整 JSON 与 1000 帧延迟）+ 50 份 GPU 遥测 CSV
  logs/segment/*.{log,csv}        25 份每轮日志（内嵌完整 JSON 与 1000 帧延迟）+ 50 份 GPU 遥测 CSV
  scripts/generate_visuals.py     双语 README 图表渲染脚本
```

## 可视化

从 `throughput-summary.json` 重新生成双语 README SVG 图表与 JSON 快照：

```bash
python benchmarks/scripts/generate_visuals.py
```

`generate_visuals.py` 会渲染 `assets/readme/benchmark-compare.{en,zh}.svg`（Detect
吞吐阶梯）以及 `assets/readme/performance.{en,zh}.svg`（社区版 → 专业版 Detect /
Segment 吞吐对比）。

## 吞吐结果

<!-- BENCH-RESULTS:START -->
### Detect（YOLO11n，FP16，静态 batch 1，640×640）

| 方案 | 版本 / commit | 均值 (ms) | 标准差 (ms) | 最小 (ms) | 最大 (ms) | 平均 QPS | 相对基线 QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics（TensorRT engine） | 8.4.239 | 1.506 | 0.051 | 1.451 | 1.561 | 664.0 | 基线 |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.939 | 0.016 | 0.923 | 0.964 | 1064.9 | +60.4% |
| TensorRT-YOLO 社区版 | 6.4 a011c1b5 | 0.862 | 0.003 | 0.860 | 0.868 | 1160.4 | +74.8% |
| TensorRT-YOLO 专业版（同步） | 6f143c1 | 0.636 | <0.001 | 0.636 | 0.636 | 1572.8 | +136.9% |
| TensorRT-YOLO 专业版（双帧） | 6f143c1 | 0.630 | 0.001 | 0.629 | 0.631 | 1586.2 | +138.9% |

### Segment（YOLO11n-seg，FP16，静态 batch 1，640×640）

| 方案 | 版本 / commit | 均值 (ms) | 标准差 (ms) | 最小 (ms) | 最大 (ms) | 平均 QPS | 相对基线 QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics（TensorRT engine） | 8.4.239 | 1.604 | 0.061 | 1.519 | 1.667 | 623.5 | 基线 |
| TensorRT-YOLO 社区版 | 6.4 a011c1b5 | 2.582 | 0.062 | 2.503 | 2.640 | 387.3 | -37.9% |
| TensorRT-YOLO 专业版（同步） | 6f143c1 | 1.707 | 0.002 | 1.705 | 1.709 | 586.0 | -6.0% |
| TensorRT-YOLO 专业版（双帧） | 6f143c1 | 1.703 | 0.001 | 1.703 | 1.705 | 587.1 | -5.9% |
| TensorRT-Alpha | v2.0 f7e92a5 | 1.015 | 0.109 | 0.933 | 1.200 | 984.8 | +57.9% |

平均延迟为 5 个轮均值的算术平均；标准差、最小与最大按这 5 个轮均值计算；`平均 QPS = 1000 / 均值 (ms)`。
相对社区版 6.4，专业版双帧在 Detect 上提升 **+36.7%** QPS，在 Segment 上提升 **+51.6%** QPS。
原始每轮记录见 `logs/detect/` 与 `logs/segment/`。
<!-- BENCH-RESULTS:END -->

完整逐轮数值见 `throughput-summary.json`。

## 精度与一致性门禁

完整指标记录于 `accuracy-summary.json`。

### 黄金样本 FP32 与预处理对齐（Pro vs Ultralytics）

- **预处理对齐（`640×640`）**：对比精确双线性参考与 Ultralytics `INTER_LINEAR` 均为 `max|diff| = 0`。
- **预处理对齐（`416×416`）**：对比精确双线性参考为 `max|diff| = 0`；对比 Ultralytics `INTER_LINEAR` 为 `max|diff| = 1`（`mean|diff| = 0.062`）。
- **FP32 检测门禁（`conf=0.25`，`iou_thr=0.5`，门禁：`min_iou ≥ 0.95`，`max|Δscore| ≤ 0.05`）**：
  - `640×640`：`8 / 8` 匹配，`min_iou = 0.9990`，`mean_iou = 0.9996`，`max|Δscore| = 0.00025`（**PASS**）。
  - `416×416`：`4 / 4` 匹配，`min_iou = 0.9926`，`mean_iou = 0.9967`，`max|Δscore| = 0.00154`（**PASS**）。

### 数据集评估（COCO128 / COCO128-seg，FP16，640×640）

| 方案 | COCO128 Detect AP50 | COCO128 Detect AP50:95 | COCO128-seg Mask AP50 | COCO128-seg Mask AP50:95 |
|---|---:|---:|---:|---:|
| Ultralytics | 0.5496 | 0.4278 | 0.4784 | 0.3332 |
| TensorRT-Alpha | 0.5500 | 0.4268 | 0.4770 | 0.3331 |
| TensorRT-YOLO 社区版 | 0.5437 | 0.4225 | 0.3357 | 0.1381 |
| TensorRT-YOLO 专业版（C++ / Python） | 0.5431 | 0.4191 | 0.4770 | 0.3220 |

## 原生 SAHI 结果（VisDrone2019-DET-val）

在完整 **VisDrone2019-DET-val** 验证集（548 张图，`38,759` 个 GT 框）上使用同一
`visdrone-yolo11n` 权重实测：`slice=640×640`、`overlap=0.2`、`GREEDY_NMM`、`IOS=0.5`、
`standard_pred=0`，不含磁盘解码与绘制。完整明细见 `sahi-summary.json`。

| 方案（口径） | 引擎 / 调度 | `960×540` (121) | `1360×765` (408) | `1920×1080` (19) | 整集 (548) | 加速比 | AP50 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics TRT Engine + 官方 `sahi` | `static b=1` 串行 | 17.89 ms | 51.68 ms | 64.60 ms | 44.67 ms (22.4 FPS) | 1.00× | 0.3837 |
| Pro Python SAHI（主口径） | `static b=1, if=1` | 1.95 ms | 4.91 ms | 6.33 ms | 4.30 ms (232.4 FPS) | 10.38× | 0.3880 |
| Pro Python SAHI（主口径） | `static b=1, if=2` | 2.19 ms | 5.41 ms | 6.74 ms | 4.74 ms (210.8 FPS) | 9.41× | 0.3880 |
| Pro Python SAHI（微批） | `dynamic mb≤4, if=2` | 1.51 ms | 2.99 ms | 3.86 ms | 2.70 ms (371.0 FPS) | 16.57× | 0.3874 |
| Pro C++ SAHI（主口径） | `static b=1, if=1` | 1.54 ms | 4.70 ms | 5.06 ms | 4.02 ms (249.0 FPS) | 11.12× | 0.3880 |
| Pro C++ SAHI（主口径） | `static b=1, if=2` | 1.54 ms | 4.71 ms | 5.07 ms | 4.02 ms (248.5 FPS) | 11.10× | 0.3880 |
| Pro C++ SAHI（微批） | `dynamic mb≤4, if=2` | 1.04 ms | 2.82 ms | 2.56 ms | 2.41 ms (414.1 FPS) | 18.50× | 0.3874 |

- **全图基线（`640×640`）**：`AP50 = 0.2262`（`AP50:95 = 0.1306`）；Pro SAHI 达到
  `AP50 = 0.3874–0.3880`（较全图提升 **+71.3%–71.6%**，高于官方 `sahi` 的 `0.3837`）。
- **相对官方 `sahi` 框一致性**：`99.7%` 匹配率（dynamic `34,276 / 34,375`；static
  `34,269 / 34,375`），`mean_iou = 0.9824`，`mean|Δscore| = 0.0013`。

## 注意事项

- 四套 harness 的计时边界不完全相同。跨方案延迟是趋势对比，不是严格同边界测量。
- Alpha Segment 未嵌入 NMS，且 ONNX 来源不同，其 Segment 吞吐不能单独归因于运行时库差异。
- COCO128 / COCO128-seg 为 128 张小规模验证集，并非完整 COCO val2017；engine 内冻结的
  置信度阈值与 NMS 会略微截断召回。
- 结果随 GPU、驱动、CUDA、TensorRT 版本、时钟与输入尺寸而变化。
