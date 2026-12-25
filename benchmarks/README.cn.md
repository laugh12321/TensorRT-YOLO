# YOLO11n 部署与 SAHI 基准测试

[English](README.md) · 中文

在相同模型、权重与 GPU 上，对各 TensorRT 部署路径做端到端性能对比，同时留存本次
RTX 4090 锁频跑次的精度一致性门禁、VisDrone2019-DET-val SAHI、多模型 Ensemble 与
Python 绑定（`pybind11` vs `nanobind`）实测结果。根 README 中的所有数值均可溯源至
`throughput-summary.json`、`accuracy-summary.json`、`sahi-summary.json`、
`ensemble-summary.json`、`pybind-summary.json` 与 `logs/`。

## 方案

| 方案 | 被测路径 |
|---|---|
| Ultralytics | 官方 `YOLO(...).export(format="engine")` + `YOLO(engine).predict()` Python 流水线 |
| TensorRT-Alpha | `IModel` C++ API（`yolov11` 检测器），原始 ONNX，未嵌入 NMS |
| TensorRT-YOLO 社区版 | 社区版 6.4（`a011c1b5`）C++ `predict()` 基准 |
| TensorRT-YOLO 专业版 | 专业版（`4cd8b75`），同步（`in-flight 1`）与双帧（`in-flight 2`），开启 CUDA Graph（Segment 使用 `EfficientMask_TRT` v1） |

吞吐基准使用 YOLO11n Detect 与 Segment，FP16，静态 batch 1，640×640，dummy BGR
输入填充值为 114。精度门禁覆盖 COCO128、COCO128-seg 与 FP32 黄金样本；SAHI 基准在
完整 VisDrone2019-DET-val 验证集（548 张图，38,759 个 GT 框）上执行。

## 环境（本跑次锁定）

| 项目 | 取值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（24564 MiB），SM 8.9 |
| 时钟 | 锁定 `SM 2520 MHz` / `Mem 10501 MHz`（每轮前后由 `*-gpu-{before,after}.csv` 校验） |
| OS | 物理机 Linux |
| CUDA Runtime / Driver | 12.6 / 570.86.15 |
| TensorRT | 10.3.0 |
| Ultralytics | 8.4.239 |
| TensorRT-Alpha | v2.0，commit `f7e92a5` |
| TensorRT-YOLO 社区版 | 6.4，commit `a011c1b5` |
| TensorRT-YOLO 专业版 | commit `4cd8b75`（`trtyolo-export` `23f094d`） |

本跑次在独立的 TensorRT-YOLO-Pro 工程中于物理机 Linux 上执行（`20261224-chunk3-clean`）。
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
  --fp16 --noTF32 --builderOptimizationLevel=5
```

TensorRT-YOLO engine（按社区版快速开始）：

```bash
trtyolo-export -i yolo11n.onnx -o yolo11n-trtyolo.onnx \
  --conf-thres 0.25 --iou-thres 0.7 --max-dets 300 -s
trtexec --onnx=yolo11n-trtyolo.onnx --saveEngine=yolo11n.engine \
  --fp16 --noTF32 --builderOptimizationLevel=5 \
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
  ensemble-summary.json           专业版多模型 Ensemble 3 轮吞吐汇总
  pybind-summary.json             Python 绑定对照汇总（社区版 pybind11 vs 专业版 nanobind）
  logs/detect/*.{log,csv}         25 份每轮日志（内嵌完整 JSON 与 1000 帧延迟）+ 50 份 GPU 遥测 CSV
  logs/segment/*.{log,csv}        25 份每轮日志（内嵌完整 JSON 与 1000 帧延迟）+ 50 份 GPU 遥测 CSV
  logs/sahi/*/*.json              脱敏后的 VisDrone2019-DET-val SAHI 汇总、分分辨率计时、精度与框匹配 JSON
  logs/ensemble/*.json            18 份 Ensemble 每轮原始 JSON（3 轮 × 6 组配置）
  logs/pybind/*.json              5 份隔离环境 Python 绑定实测 JSON
  scripts/generate_visuals.py     双语 README 图表渲染脚本
```

## 可视化

从 `throughput-summary.json` 与 `sahi-summary.json` 重新生成双语 README SVG 图表与 JSON 快照：

```bash
python benchmarks/scripts/generate_visuals.py
```

`generate_visuals.py` 会渲染 `assets/readme/benchmark-compare.{en,zh}.svg`（Detect
吞吐阶梯）、`assets/readme/performance.{en,zh}.svg`（社区版 → 专业版 Detect /
Segment 吞吐对比）以及 `assets/readme/sahi-compare.{en,zh}.svg`（VisDrone2019-DET-val
SAHI 端到端延迟对比）。

## 吞吐结果

<!-- BENCH-RESULTS:START -->
### Detect（YOLO11n，FP16，静态 batch 1，640×640）

| 方案 | 版本 / commit | 均值 (ms) | 标准差 (ms) | 最小 (ms) | 最大 (ms) | 平均 QPS | 相对基线 QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics（TensorRT engine） | 8.4.239 | 1.506 | 0.051 | 1.451 | 1.561 | 664.0 | 基线 |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.925 | 0.029 | 0.900 | 0.959 | 1080.8 | +62.8% |
| TensorRT-YOLO 社区版 | 6.4 a011c1b5 | 0.855 | 0.003 | 0.851 | 0.859 | 1170.1 | +76.2% |
| TensorRT-YOLO 专业版（同步） | 4cd8b75 | 0.622 | 0.001 | 0.621 | 0.624 | 1606.5 | +141.9% |
| TensorRT-YOLO 专业版（双帧） | 4cd8b75 | 0.620 | 0.001 | 0.620 | 0.622 | 1612.1 | +142.8% |

### Segment（YOLO11n-seg，FP16，静态 batch 1，640×640）

| 方案 | 版本 / commit | 均值 (ms) | 标准差 (ms) | 最小 (ms) | 最大 (ms) | 平均 QPS | 相对基线 QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| Ultralytics（TensorRT engine） | 8.4.239 | 1.604 | 0.061 | 1.519 | 1.667 | 623.5 | 基线 |
| TensorRT-YOLO 社区版 | 6.4 a011c1b5 | 2.614 | 0.002 | 2.611 | 2.617 | 382.5 | -38.7% |
| TensorRT-YOLO 专业版（同步） | 4cd8b75 | 0.713 | 0.001 | 0.712 | 0.714 | 1402.0 | +124.8% |
| TensorRT-YOLO 专业版（双帧） | 4cd8b75 | 0.711 | 0.001 | 0.710 | 0.712 | 1406.9 | +125.6% |
| TensorRT-Alpha | v2.0 f7e92a5 | 0.911 | 0.012 | 0.901 | 0.930 | 1097.8 | +76.1% |

平均延迟为 5 个轮均值的算术平均；标准差、最小与最大按这 5 个轮均值计算；`平均 QPS = 1000 / 均值 (ms)`。
相对社区版 6.4，专业版双帧在 Detect 上提升 **+37.8%** QPS，在 Segment 上提升 **+267.8%（3.68×）** QPS。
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
| TensorRT-YOLO 社区版 | 0.5437 | 0.4225 | 0.3358 | 0.1381 |
| TensorRT-YOLO 专业版（C++ / Python） | 0.5431 | 0.4191 | 0.4785 | 0.3245 |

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

- **全图基线（`640×640`）**：`AP50 = 0.2262`（`AP50:95 = 0.1424`）；Pro SAHI 达到
  `AP50 = 0.3874–0.3880`（较全图提升 **+71.3%–71.6%**，高于官方 `sahi` 的 `0.3837`）。
- **相对官方 `sahi` 框一致性**：`99.7%` 匹配率（dynamic `34,276 / 34,375`；static
  `34,269 / 34,375`），`mean_iou = 0.9824`，`mean|Δscore| = 0.0013`。
- 脱敏后的分方案汇总、分分辨率计时、精度与框匹配 JSON 留存于 `logs/sahi/`。

## 多模型 Ensemble 结果（专业版 C++ 入口）

在同台 RTX 4090 锁频环境下实测（`YOLO11n` FP16，`batch=1`，`640×640`，预热 300 帧，
3 轮 × 1000 帧）。一次加载多个 member 并共享 GPU 前处理与输入显存；社区版无此 API。
完整逐轮记录见 `ensemble-summary.json` 与 `logs/ensemble/`。

| Ensemble 组合 | 专业版同步 (`if=1`) 均值 (ms) | 专业版同步 (`if=1`) QPS | 专业版双帧 (`if=2`) 均值 (ms) | 专业版双帧 (`if=2`) QPS |
|---|---:|---:|---:|---:|
| **Detect ×2** | 0.7910 | 1264.2 | 0.6759 | **1479.5** |
| **Detect + Segment** | 0.9011 | 1109.8 | 0.7842 | **1275.2** |
| **Segment ×2** | 0.9628 | 1038.6 | 0.8182 | **1222.2** |

## Python 绑定对照（`pybind11` vs `nanobind`）

在隔离 Conda 环境（Python 3.10.22、NumPy 2.2.6、PyTorch 2.14.1+cu126）与同台 RTX 4090
锁频环境下实测（`YOLO11n` FP16，`batch=1`，`640×640`，预热 300 帧 + 1000 帧）。完整记录见
`pybind-summary.json` 与 `logs/pybind/`。

| 对比维度 | 社区版（`pybind11`） | 专业版（`nanobind`） | 结论 |
|---|---:|---:|---|
| 推理 + 结果消费（Detect） | 1132.3 QPS（0.883 ms） | **1353.5 QPS（0.739 ms）** | +19.5%，零拷贝视图 |
| 推理 + 结果消费（Segment） | 374.5 QPS（2.670 ms） | **1203.0 QPS（0.831 ms）** | **3.21×**，零拷贝视图 |
| 2 线程并发（Detect） | 1163.1 QPS（持有 GIL） | **2308.8 QPS（释放 GIL）** | **1.99×** |
| 2 线程并发（Segment） | 379.6 QPS（持有 GIL） | **2003.0 QPS（释放 GIL）** | **5.28×** |
| GPU 零拷贝输入（Detect） | N/A | **1888.2 QPS（0.530 ms）** | `__cuda_array_interface__`（跳过 H2D） |
| GPU 零拷贝输入（Segment） | N/A | **1612.8 QPS（0.620 ms）** | `__cuda_array_interface__`（跳过 H2D） |
| 异步流水 `in-flight=2`（Detect / Segment） | N/A | **1601.4 / 1402.3 QPS** | 相对 C++ 保留率 **99.18% / 99.03%** |
| Ensemble（Detect + Segment，`if=2`） | N/A | **1268.1 QPS（p50 0.784 ms）** | 与 C++ 原生 1275.2 QPS 持平 |

## 注意事项

- 四套 harness 的计时边界不完全相同。跨方案延迟是趋势对比，不是严格同边界测量。
- Alpha Segment 未嵌入 NMS，且 ONNX 来源不同，其 Segment 吞吐不能单独归因于运行时库差异。
- COCO128 / COCO128-seg 为 128 张小规模验证集，并非完整 COCO val2017；engine 内冻结的
  置信度阈值与 NMS 会略微截断召回。
- 结果随 GPU、驱动、CUDA、TensorRT 版本、时钟与输入尺寸而变化。
