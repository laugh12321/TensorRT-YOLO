"""Render the benchmark section of README.md / README.cn.md from raw results.

The two READMEs share one template, so their tables, numbers    and conditions are
identical by construction. Re-run after any benchmark change:

    python benchmarks/scripts/render_readme.py
"""

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPO = Path(__file__).resolve().parents[2]

START = "<!-- BENCHMARK:START -->"
END = "<!-- BENCHMARK:END -->"
BENCH_START = "<!-- BENCH-RESULTS:START -->"
BENCH_END = "<!-- BENCH-RESULTS:END -->"

GIF = "assets/readme/benchmark-compare.{lang}.gif"
PNG = "assets/readme/benchmark-compare.{lang}.png"


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def version_labels(summary, env):
    packages = env.get("packages", {})
    labels = {}
    labels["ultralytics"] = packages.get("ultralytics", "unknown")
    alpha = env.get("tensorrt_alpha_commit", "")
    labels["tensorrt-alpha"] = f"v2.0 {alpha[:7]}".strip()
    yolo = env.get("tensorrt_yolo_commit", "")
    labels["tensorrt-yolo"] = f"6.4 {yolo[:7]}".strip()
    return labels


def table_lines(summary, env, zh):
    labels = version_labels(summary, env)
    rows = []
    if zh:
        rows.append("| 方案 | 版本 / commit | 平均延迟 (ms) | 平均 QPS | 标准差 (ms) | 延迟降低幅度 |")
    else:
        rows.append("| Scheme | Version / commit | Mean latency (ms) | Mean QPS | SD (ms) | Latency improvement |")
    rows.append("|---|---|---|---|---|---|")
    schemes = summary.get("schemes", {})
    for key in ("ultralytics", "tensorrt-alpha", "tensorrt-yolo"):
        entry = schemes.get(key)
        if not entry:
            continue
        delta = entry["delta_ms_pct"]
        if abs(delta) < 0.05:
            delta_text = "baseline" if not zh else "基线"
        else:
            improvement = -delta
            text = f"{improvement:+.1f}%"
            if improvement > 0:
                text += f" ({entry['speedup_vs_baseline']:.2f}x)"
            if zh:
                text = f"{improvement:+.1f}%" + (f"（{entry['speedup_vs_baseline']:.2f}×）" if improvement > 0 else "")
            delta_text = text
        display = {"ultralytics": "Ultralytics", "tensorrt-alpha": "TensorRT-Alpha", "tensorrt-yolo": "TensorRT-YOLO"}[key]
        rows.append(
            f"| {display} | {labels[key]} | {entry['mean_ms']:.2f} | {entry['qps']:.1f} "
            f"| {entry['sd_round_ms']:.3f} | {delta_text} |"
        )
    return rows


def conditions(env, summary, zh):
    gpu_info = env.get("gpu") or {}
    gpu_name = gpu_info.get("name") or "unknown GPU"
    mem = gpu_info.get("total_memory_mib")
    cap = gpu_info.get("capability")
    driver = None
    for line in env.get("nvidia_smi_gpus") or []:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            driver = parts[1]
            break
    gpu = gpu_name
    if mem:
        gpu += f", {mem} MiB"
    if cap:
        gpu += f", SM {cap}"
    os_name = env.get("os", "")
    if "Windows-10" in os_name:
        os_name = "Windows 10 19045"
    trt = env.get("packages", {}).get("tensorrt", "unknown")
    rounds = summary.get("rounds", 5)
    iters = next(iter(summary.get("schemes", {}).values()), {}).get("iters", 1000)
    warmup = next(iter(summary.get("schemes", {}).values()), {}).get("warmup", 100)
    driver_zh = f"驱动 {driver}" if driver else "驱动版本见 benchmarks/results/environment.json"
    driver_en = f"driver {driver}" if driver else "driver recorded in benchmarks/results/environment.json"
    if zh:
        return [
            f"- **测试条件**：{gpu}；{driver_zh}；CUDA 12.6；TensorRT {trt}；{os_name}；YOLO11n Detect，FP16，batch 1，640×640。",
            f"- **测量协议**：预热 {warmup} 帧后，每方案测 {rounds} 轮 × {iters} 帧，每轮为独立进程；取 {rounds} 轮均值的算术平均，标准差按轮均值计算。",
            "- **统计范围**：端到端单帧延迟 = 预处理 + 推理 + 后处理；不含图片解码与结果绘制；TensorRT-YOLO 使用默认 CUDA Graph 路径。",
            "- 复现脚本、固定输入与原始结果见 [`benchmarks/`](benchmarks/README.md)；结果随硬件、驱动与软件版本变化。",
        ]
    return [
        f"- **Setup**: {gpu}; {driver_en}; CUDA 12.6; TensorRT {trt}; {os_name}; YOLO11n Detect, FP16, batch 1, 640×640.",
        f"- **Protocol**: {warmup}-frame warmup, then {rounds} rounds × {iters} frames per scheme, one fresh process per round; final value is the mean of the {rounds} round means, SD across round means.",
        "- **Scope**: end-to-end single-frame latency = preprocessing + inference + postprocessing; image decoding and result rendering excluded; TensorRT-YOLO runs its default CUDA Graph path.",
        "- Reproducible scripts, fixed inputs and raw results: [`benchmarks/`](benchmarks/README.md). Results vary with hardware, driver and software versions.",
    ]


def section(lang, summary, env):
    zh = lang == "zh"
    title = "## 性能对比" if zh else "## Benchmark"
    intro = (
        "在单台机器上以独立进程测量同一份 YOLO11n Detect 权重（FP16、batch 1、640×640）的端到端单帧延迟"
        "（预处理 + 推理 + 后处理）。所有数字均由 [`benchmarks/`](benchmarks/README.md) 脚本生成，"
        "可追溯至 `benchmarks/results/summary.json`。"
        if zh
        else "End-to-end single-frame latency (preprocessing + inference + postprocessing) for the same "
        "YOLO11n Detect weights, FP16, batch 1, 640×640, measured on one machine with one process per scheme. "
        "Every number is generated by the scripts in [`benchmarks/`](benchmarks/README.md) and traces to "
        "`benchmarks/results/summary.json`."
    )
    lines = [
        START,
        title,
        "",
        '<div align="center">',
        f'  <img src="{GIF.format(lang=lang)}" alt="{"三方案端到端延迟与 QPS 对比" if zh else "End-to-end latency and QPS comparison of the three TensorRT deployment paths"}" width="100%" style="display:block;margin:0 auto;">',
        "</div>",
        "",
        f'<sub>{"动图展示；静态版见" if zh else "Animated comparison; static frame:"} <a href="{PNG.format(lang=lang)}">{PNG.format(lang=lang)}</a></sub>',
        "",
        intro,
        "",
        '<div align="center">',
        "",
        *table_lines(summary, env, zh),
        "",
        "</div>",
        "",
        *conditions(env, summary, zh),
        END,
    ]
    return "\n".join(lines)


def update(path, lang, summary, env):
    text = path.read_text(encoding="utf-8")
    body = section(lang, summary, env)
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        return head + body + tail
    anchor = "## 核心优势" if lang == "zh" else "## Key advantages"
    return text.replace(anchor, body + "\n\n" + anchor, 1)


def add_nav(path, lang):
    text = path.read_text(encoding="utf-8")
    link = '<a href="#性能对比">性能对比</a> ·\n    ' if lang == "zh" else '<a href="#benchmark">Benchmark</a> ·\n    '
    target = '<a href="#核心优势">' if lang == "zh" else '<a href="#key-advantages">'
    if 'href="#性能对比"' in text or 'href="#benchmark"' in text:
        return
    if target in text:
        text = text.replace(target, link + target, 1)
        path.write_text(text, encoding="utf-8")


def bench_results_section(summary, env):
    labels = version_labels(summary, env)
    lines = [
        BENCH_START,
        "| Scheme | Version / commit | Mean (ms) | SD (ms) | Min (ms) | Max (ms) | Mean QPS | Latency improvement |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("ultralytics", "tensorrt-alpha", "tensorrt-yolo"):
        entry = summary["schemes"].get(key)
        if not entry:
            continue
        display = {"ultralytics": "Ultralytics", "tensorrt-alpha": "TensorRT-Alpha",
                   "tensorrt-yolo": "TensorRT-YOLO"}[key]
        delta = entry["delta_ms_pct"]
        delta_text = "baseline" if abs(delta) < 0.05 else f"{-delta:+.1f}%"
        lines.append(
            f"| {display} | {labels[key]} | {entry['mean_ms']:.3f} | {entry['sd_round_ms']:.3f} "
            f"| {entry['min_round_ms']:.3f} | {entry['max_round_ms']:.3f} "
            f"| {entry['qps']:.1f} | {delta_text} |"
        )
    lines += [
        "",
        "Mean latency is the arithmetic mean of the round means; SD, min and max are",
        "across those round means. Raw per-round values: `results/raw/`, `results/rounds.csv`.",
        "Engine-only trtexec numbers live in `results/engine_only.json`; trtexec could not",
        "load the Ultralytics-built engine here, so its pure inference time is the per-round",
        "`stage_infer_ms` in `results/rounds.csv` instead. Engine-only numbers are not the",
        "end-to-end metric.",
        BENCH_END,
    ]
    return "\n".join(lines)


def update_bench_readme(summary, env):
    path = REPO / "benchmarks" / "README.md"
    text = path.read_text(encoding="utf-8")
    body = bench_results_section(summary, env)
    if BENCH_START in text and BENCH_END in text:
        head, rest = text.split(BENCH_START, 1)
        _, tail = rest.split(BENCH_END, 1)
        text = head + body + tail
    else:
        text = text.replace("## Results\n", "## Results\n\n" + body + "\n", 1)
    path.write_text(text, encoding="utf-8")
    print("updated benchmarks/README.md")


def main():
    summary = load("summary.json")
    env = load("environment.json")
    if not summary.get("schemes"):
        raise SystemExit("results/summary.json missing; run run_benchmarks.py first")
    for name, lang in (("README.md", "en"), ("README.cn.md", "zh")):
        path = REPO / name
        add_nav(path, lang)
        path.write_text(update(path, lang, summary, env), encoding="utf-8")
        print("updated", name)
    update_bench_readme(summary, env)


if __name__ == "__main__":
    main()
