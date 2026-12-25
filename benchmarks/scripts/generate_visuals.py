"""Render bilingual README benchmark SVGs from benchmarks/*.json.

Precision Craft Edition — aligned with the TensorRT-YOLO website design system
(obsidian/graphite surfaces, 1px hairline borders, specular top light, and
dedicated right-aligned numeric readout columns):

1. benchmark-compare.{en,zh}.svg — Detect throughput ladder
   (Ultralytics TRT → TensorRT-Alpha → Community 6.4 → Pro dual-frame)
2. performance.{en,zh}.svg — Community → Pro Detect & Segment throughput
3. sahi-compare.{en,zh}.svg — VisDrone2019-DET-val Native GPU SAHI latency
   and accuracy parity vs Ultralytics TRT + official sahi
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

BENCHMARKS = Path(__file__).resolve().parents[1]
THROUGHPUT_SUMMARY = BENCHMARKS / "throughput-summary.json"
SAHI_SUMMARY = BENCHMARKS / "sahi-summary.json"
ASSETS = BENCHMARKS.parent / "assets" / "readme"

W = 1200
TASKS = ("detect", "segment")
LADDER = ("ultralytics", "tensorrt-alpha", "community", "pro")
UPGRADE = ("community", "pro")
SAHI_RESOLUTIONS = ("960x540", "1360x765", "1920x1080")

VERSIONS = {
    "ultralytics": "v8.4.239",
    "tensorrt-alpha": "v2.0 f7e92a5",
    "community": "6.4 a011c1b5",
    "pro": "4cd8b75",
}

LABELS = {
    "en": {
        "ultralytics": "Ultralytics (TRT engine)",
        "tensorrt-alpha": "TensorRT-Alpha",
        "community": "TensorRT-YOLO Community",
        "pro": "TensorRT-YOLO Pro",
    },
    "zh": {
        "ultralytics": "Ultralytics（TRT engine）",
        "tensorrt-alpha": "TensorRT-Alpha",
        "community": "TensorRT-YOLO 社区版",
        "pro": "TensorRT-YOLO 专业版",
    },
}

FILLS = {
    "ultralytics": "url(#baseline)",
    "tensorrt-alpha": "url(#alpha)",
    "community": "url(#community)",
    "pro": "url(#pro)",
}

DELTA_COLOR = {
    "ultralytics": "#7e818a",
    "tensorrt-alpha": "#76b900",
    "community": "#3dd3ff",
    "pro": "#9af0ff",
}

TEXT = {
    "en": {
        "ladder_kicker": "01 / BENCHMARK",
        "ladder_title": "YOLO11n Detect End-to-End Throughput (Higher is Better)",
        "ladder_meta": "RTX 4090 (SM 2520 / Mem 10501 MHz) · CUDA 12.6 · TensorRT 10.3.0 · 5 × 1000 frames",
        "ladder_leg_base": "Baseline",
        "ladder_leg_alpha": "TensorRT-Alpha",
        "ladder_leg_oss": "Community 6.4",
        "ladder_leg_pro": "Pro",
        "ladder_footer": "All metrics trace to benchmarks/throughput-summary.json · Preprocess + TRT Engine + Postprocess (excl. disk decode & render)",
        "ladder_aria": "Detect throughput ladder from Ultralytics to Pro",
        "ladder_desc": "Measured end-to-end Detect QPS for four TensorRT deployment paths: Ultralytics TRT engine, TensorRT-Alpha, Community 6.4, and Pro.",
        "baseline": "Baseline",
        "upgrade_kicker": "TENSORRT-YOLO PRO · THROUGHPUT",
        "upgrade_title": "Community → Pro End-to-End Throughput (Higher is Better)",
        "upgrade_meta": "YOLO11n · FP16 · batch = 1 · 640 × 640 · CUDA Graph · RTX 4090 locked",
        "upgrade_leg_oss": "Community 6.4",
        "upgrade_leg_pro": "Pro",
        "upgrade_detect": "Object Detection",
        "upgrade_segment": "Instance Segmentation",
        "upgrade_footer": "Warmup 300 · 5 × 1000 frames · Mean QPS = 1000 / mean ms · benchmarks/throughput-summary.json",
        "upgrade_aria": "Community versus Pro Detect and Segment throughput",
        "upgrade_desc": "Measured wall-clock QPS for Community 6.4 and Pro on YOLO11n Detect and Segment.",
        "sahi_kicker": "TENSORRT-YOLO PRO · NATIVE GPU SAHI",
        "sahi_title": "Native SAHI End-to-End Latency (Lower is Better)",
        "sahi_meta": "VisDrone2019-DET-val (548 images) · slice 640×640 · overlap 0.2 · RTX 4090",
        "sahi_leg_base": "Ultralytics TRT + official sahi",
        "sahi_leg_pro": "Pro SAHI",
        "sahi_img_unit": "{n} images",
        "sahi_overall": "Overall Mean",
        "sahi_overall_sub": "548 images",
        "sahi_box_match": "Box Match @0.5",
        "sahi_footer": "Same weights visdrone-yolo11n · Primary b=1: {b1_ms:.2f} ms ({b1_x:.2f}×) · Native C++: {cpp_ms:.2f} ms ({cpp_x:.2f}×) · benchmarks/sahi-summary.json",
        "sahi_aria": "Native SAHI end-to-end latency comparison: Pro vs Ultralytics + official sahi",
        "sahi_desc": "Measured end-to-end SAHI latency and AP parity on VisDrone2019-DET-val across resolutions.",
    },
    "zh": {
        "ladder_kicker": "01 / BENCHMARK",
        "ladder_title": "YOLO11n Detect 端到端吞吐（越高越好）",
        "ladder_meta": "RTX 4090 (SM 2520 / Mem 10501 MHz) · CUDA 12.6 · TensorRT 10.3.0 · 5 × 1000 帧",
        "ladder_leg_base": "基线",
        "ladder_leg_alpha": "TensorRT-Alpha",
        "ladder_leg_oss": "社区版 6.4",
        "ladder_leg_pro": "专业版",
        "ladder_footer": "所有数值可追溯至 benchmarks/throughput-summary.json · 预处理 + TRT 推理 + 后处理（不含磁盘解码与渲染）",
        "ladder_aria": "从 Ultralytics 到专业版的 Detect 吞吐阶梯",
        "ladder_desc": "实测四条 TensorRT 部署路径的 Detect 墙钟 QPS：Ultralytics engine、TensorRT-Alpha、社区版 6.4 与专业版。",
        "baseline": "基线",
        "upgrade_kicker": "TENSORRT-YOLO PRO · THROUGHPUT",
        "upgrade_title": "社区版 → 专业版端到端吞吐（越高越好）",
        "upgrade_meta": "YOLO11n · FP16 · batch = 1 · 640 × 640 · CUDA Graph · RTX 4090 锁频",
        "upgrade_leg_oss": "社区版 6.4",
        "upgrade_leg_pro": "专业版",
        "upgrade_detect": "目标检测 Detect",
        "upgrade_segment": "实例分割 Segment",
        "upgrade_footer": "预热 300 次 · 5 × 1000 帧 · 平均 QPS = 1000 / 均值 ms · benchmarks/throughput-summary.json",
        "upgrade_aria": "社区版与专业版 Detect、Segment 吞吐对比",
        "upgrade_desc": "实测社区版 6.4 与专业版在检测与分割上的墙钟 QPS。",
        "sahi_kicker": "TENSORRT-YOLO PRO · NATIVE GPU SAHI",
        "sahi_title": "原生 SAHI 端到端延迟对比（越低越好）",
        "sahi_meta": "VisDrone2019-DET-val（548 张图）· 切片 640×640 · 重叠率 0.2 · RTX 4090",
        "sahi_leg_base": "Ultralytics TRT + 官方 sahi",
        "sahi_leg_pro": "专业版 SAHI",
        "sahi_img_unit": "{n} 张图",
        "sahi_overall": "全集均值",
        "sahi_overall_sub": "共 548 张图",
        "sahi_box_match": "框匹配率 @0.5",
        "sahi_footer": "同权重 visdrone-yolo11n · 同 b=1 静态主口径 {b1_ms:.2f} ms（{b1_x:.2f}×）· C++ 原生 {cpp_ms:.2f} ms（{cpp_x:.2f}×）· benchmarks/sahi-summary.json",
        "sahi_aria": "原生 SAHI 端到端延迟对比：专业版 vs Ultralytics + 官方 sahi",
        "sahi_desc": "在 VisDrone2019-DET-val 全集 548 张图上实测 Ultralytics TRT + 官方 sahi 与专业版原生 GPU SAHI 的端到端延迟与精度对比。",
    },
}


def svg_font(lang: str) -> str:
    if lang == "zh":
        return 'Inter,-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Segoe UI",sans-serif'
    return 'Inter,-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Arial,sans-serif'


def mono_font() -> str:
    return '"JetBrains Mono",ui-monospace,"SF Mono",Menlo,Consolas,monospace'


def load_throughput() -> dict:
    raw = json.loads(THROUGHPUT_SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for task in TASKS:
        block = raw[task]
        ultra_qps = 1000.0 / block["ultra"]["mean_frame_ms"]
        alpha_qps = 1000.0 / block["alpha"]["mean_frame_ms"]
        community_qps = 1000.0 / block["oss"]["mean_frame_ms"]
        pro_qps = 1000.0 / block["pro-if2"]["mean_frame_ms"]
        out[task] = {
            "ultralytics": {
                "qps": ultra_qps,
                "mean_ms": block["ultra"]["mean_frame_ms"],
                "sd_ms": block["ultra"]["sd_frame_ms"],
                "delta_vs_ultra": 0.0,
                "delta_vs_community": None,
            },
            "tensorrt-alpha": {
                "qps": alpha_qps,
                "mean_ms": block["alpha"]["mean_frame_ms"],
                "sd_ms": block["alpha"]["sd_frame_ms"],
                "delta_vs_ultra": (alpha_qps / ultra_qps - 1) * 100,
                "delta_vs_community": None,
            },
            "community": {
                "qps": community_qps,
                "mean_ms": block["oss"]["mean_frame_ms"],
                "sd_ms": block["oss"]["sd_frame_ms"],
                "delta_vs_ultra": (community_qps / ultra_qps - 1) * 100,
                "delta_vs_community": 0.0,
            },
            "pro": {
                "qps": pro_qps,
                "mean_ms": block["pro-if2"]["mean_frame_ms"],
                "sd_ms": block["pro-if2"]["sd_frame_ms"],
                "delta_vs_ultra": (pro_qps / ultra_qps - 1) * 100,
                "delta_vs_community": (pro_qps / community_qps - 1) * 100,
            },
        }
    return out


def load_sahi() -> dict:
    return json.loads(SAHI_SUMMARY.read_text(encoding="utf-8"))


def defs_block(lang: str) -> str:
    return f"""  <defs>
    <linearGradient id="surface" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0d0f14"/><stop offset="100%" stop-color="#07080b"/></linearGradient>
    <linearGradient id="specular" x1="0" y1="0" x2="1" y2="0"><stop offset="8%" stop-color="#9af0ff" stop-opacity="0"/><stop offset="50%" stop-color="#9af0ff" stop-opacity=".55"/><stop offset="92%" stop-color="#9af0ff" stop-opacity="0"/></linearGradient>
    <linearGradient id="baseline" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#52555e"/><stop offset="100%" stop-color="#757985"/></linearGradient>
    <linearGradient id="alpha" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#5a8f00"/><stop offset="100%" stop-color="#76b900"/></linearGradient>
    <linearGradient id="community" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#0074d9"/><stop offset="100%" stop-color="#3dd3ff"/></linearGradient>
    <linearGradient id="pro" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#12c8f5"/><stop offset="100%" stop-color="#9af0ff"/></linearGradient>
    <style>
      text{{font-family:{svg_font(lang)}}}.mono{{font-family:{mono_font()}}}
      .bar{{transform-box:fill-box;transform-origin:left center;animation:grow 1.05s cubic-bezier(.22,1,.36,1) both}}
      .d1{{animation-delay:.10s}}.d2{{animation-delay:.20s}}.d3{{animation-delay:.30s}}.d4{{animation-delay:.40s}}
      .pulse{{animation:pulse 2.8s ease-in-out infinite}}
      @keyframes grow{{from{{transform:scaleX(0)}}}}@keyframes pulse{{50%{{opacity:.35}}}}
      @media(prefers-reduced-motion:reduce){{.bar,.pulse{{animation:none}}}}
    </style>
  </defs>"""


def frame_shell(height: int) -> str:
    return f"""  <rect x=".5" y=".5" width="{W - 1}" height="{height - 1}" rx="20" fill="url(#surface)" stroke="#ffffff" stroke-opacity=".13"/>
  <rect x="20" y="0" width="{W - 40}" height="1.5" fill="url(#specular)"/>"""


def bar_w(value: float, maximum: float, track_w: int, min_w: float = 8.0) -> float:
    return round(max(track_w * (value / maximum), min_w), 1)


def render_ladder(data: dict, lang: str) -> str:
    t = TEXT[lang]
    schemes = data["detect"]
    height = 448
    maximum = max(schemes[k]["qps"] for k in LADDER)

    track_x = 328
    track_w = 576
    bar_h = 12
    readout_x = 1044
    delta_x = 1156
    y0 = 126
    row_h = 56
    row_gap = 8

    # Right-aligned legend in header
    if lang == "zh":
        legend_items = [
            (726, "#646770", t["ladder_leg_base"]),
            (790, "#76b900", t["ladder_leg_alpha"]),
            (922, "url(#community)", t["ladder_leg_oss"]),
            (1032, "url(#pro)", t["ladder_leg_pro"]),
        ]
    else:
        legend_items = [
            (694, "#646770", t["ladder_leg_base"]),
            (786, "#76b900", t["ladder_leg_alpha"]),
            (922, "url(#community)", t["ladder_leg_oss"]),
            (1058, "url(#pro)", t["ladder_leg_pro"]),
        ]
    legend_svg = "\n".join(
        f'  <rect x="{lx}" y="29" width="9" height="9" rx="2" fill="{lfill}"/>'
        f'<text x="{lx + 15}" y="38" fill="#b4b6be" font-size="12" font-weight="500">{escape(llabel)}</text>'
        for lx, lfill, llabel in legend_items
    )

    rows = []
    for i, key in enumerate(LADDER):
        entry = schemes[key]
        ry = y0 + i * (row_h + row_gap)
        cy = ry + row_h / 2
        w = bar_w(entry["qps"], maximum, track_w)
        delay = f" d{i}" if i else ""
        sub = f'{VERSIONS[key]} · {entry["mean_ms"]:.2f} ms · SD {entry["sd_ms"]:.3f} ms'
        qps_text = f'{entry["qps"]:.1f} QPS'
        delta_text = t["baseline"] if key == "ultralytics" else f'{entry["delta_vs_ultra"]:+.1f}%'
        is_pro = key == "pro"

        if is_pro:
            rows.append(
                f'  <rect x="34" y="{ry}" width="{W - 68}" height="{row_h}" rx="12" fill="#9af0ff" fill-opacity=".038" stroke="#9af0ff" stroke-opacity=".16"/>'
                f'\n  <rect x="34" y="{ry + 10}" width="3" height="{row_h - 20}" rx="1.5" fill="url(#pro)"/>'
            )

        name_fill = "#ffffff" if is_pro else "#f5f5f7"
        readout_fill = "#9af0ff" if is_pro else "#f5f5f7"
        rows.append(
            f'  <text x="48" y="{ry + 24}" fill="{name_fill}" font-size="14" font-weight="600">{escape(LABELS[lang][key])}</text>\n'
            f'  <text class="mono" x="48" y="{ry + 43}" fill="#7e818a" font-size="11.5">{escape(sub)}</text>\n'
            f'  <rect x="{track_x}" y="{cy - bar_h / 2:.1f}" width="{track_w}" height="{bar_h}" rx="6" fill="#ffffff" fill-opacity=".05"/>\n'
            f'  <rect class="bar{delay}" x="{track_x}" y="{cy - bar_h / 2:.1f}" width="{w}" height="{bar_h}" rx="6" fill="{FILLS[key]}"/>\n'
            f'  <text class="mono" x="{readout_x}" y="{cy + 5:.1f}" text-anchor="end" fill="{readout_fill}" font-size="13.5" font-weight="700">{escape(qps_text)}</text>\n'
            f'  <text class="mono" x="{delta_x}" y="{cy + 5:.1f}" text-anchor="end" fill="{DELTA_COLOR[key]}" font-size="13.5" font-weight="700">{escape(delta_text)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(t["ladder_aria"])}</title>
  <desc id="desc">{escape(t["ladder_desc"])}</desc>
{defs_block(lang)}
{frame_shell(height)}

  <text class="mono" x="44" y="38" fill="#3dd3ff" font-size="11" font-weight="600" letter-spacing="1.6">{escape(t["ladder_kicker"])}</text>
  <text x="44" y="64" fill="#f5f5f7" font-size="21" font-weight="700">{escape(t["ladder_title"])}</text>
  <text class="mono" x="44" y="86" fill="#7e818a" font-size="12">{escape(t["ladder_meta"])}</text>
{legend_svg}

  <line x1="44" y1="106" x2="{W - 44}" y2="106" stroke="#ffffff" stroke-opacity=".08"/>

{chr(10).join(rows)}

  <line x1="44" y1="396" x2="{W - 44}" y2="396" stroke="#ffffff" stroke-opacity=".08"/>
  <text class="mono" x="44" y="424" fill="#7e818a" font-size="11.5">{escape(t["ladder_footer"])}</text>
  <circle class="pulse d3" cx="{W - 48}" cy="420" r="4" fill="#76b900"/>
</svg>
"""


def render_upgrade(data: dict, lang: str) -> str:
    t = TEXT[lang]
    height = 360
    track_x = 278
    track_w = 592
    bar_h = 11
    bar_gap = 12
    readout_x = 1024
    delta_x = 1156

    if lang == "zh":
        legend_items = [
            (986, "url(#community)", t["upgrade_leg_oss"]),
            (1094, "url(#pro)", t["upgrade_leg_pro"]),
        ]
    else:
        legend_items = [
            (964, "url(#community)", t["upgrade_leg_oss"]),
            (1098, "url(#pro)", t["upgrade_leg_pro"]),
        ]
    legend_svg = "\n".join(
        f'  <rect x="{lx}" y="29" width="9" height="9" rx="2" fill="{lfill}"/>'
        f'<text x="{lx + 15}" y="38" fill="#b4b6be" font-size="12" font-weight="500">{escape(llabel)}</text>'
        for lx, lfill, llabel in legend_items
    )

    groups = [
        ("detect", t["upgrade_detect"], 128, 0),
        ("segment", t["upgrade_segment"], 224, 2),
    ]
    body = []
    for idx, (task_key, title_txt, gy, delay_base) in enumerate(groups):
        schemes = data[task_key]
        oss = schemes["community"]
        pro = schemes["pro"]
        maximum = max(oss["qps"], pro["qps"])
        oss_w = bar_w(oss["qps"], maximum, track_w)
        pro_w = bar_w(pro["qps"], maximum, track_w)

        box_h = 74
        top_bar_y = gy + 20
        bot_bar_y = top_bar_y + bar_h + bar_gap
        mid_y = gy + box_h / 2
        sub_ms = f'{oss["mean_ms"]:.4f} → {pro["mean_ms"]:.4f} ms'
        delta_txt = f'{pro["delta_vs_community"]:+.1f}%'

        if idx == 1:
            body.append(f'  <line x1="44" y1="{gy - 11}" x2="{W - 44}" y2="{gy - 11}" stroke="#ffffff" stroke-opacity=".06"/>')

        d0 = f" d{delay_base}" if delay_base else ""
        d1 = f" d{delay_base + 1}"
        body.append(
            f'  <text x="48" y="{gy + 31}" fill="#f5f5f7" font-size="15" font-weight="600">{escape(title_txt)}</text>\n'
            f'  <text class="mono" x="48" y="{gy + 51}" fill="#7e818a" font-size="12">{escape(sub_ms)}</text>\n'
            f'  <rect x="{track_x}" y="{top_bar_y}" width="{track_w}" height="{bar_h}" rx="5.5" fill="#ffffff" fill-opacity=".05"/>\n'
            f'  <rect class="bar{d0}" x="{track_x}" y="{top_bar_y}" width="{oss_w}" height="{bar_h}" rx="5.5" fill="url(#community)"/>\n'
            f'  <text class="mono" x="{readout_x}" y="{top_bar_y + 9.5:.1f}" text-anchor="end" fill="#b4b6be" font-size="12.5" font-weight="600">{oss["qps"]:.1f} QPS</text>\n'
            f'  <rect x="{track_x}" y="{bot_bar_y}" width="{track_w}" height="{bar_h}" rx="5.5" fill="#ffffff" fill-opacity=".05"/>\n'
            f'  <rect class="bar{d1}" x="{track_x}" y="{bot_bar_y}" width="{pro_w}" height="{bar_h}" rx="5.5" fill="url(#pro)"/>\n'
            f'  <text class="mono" x="{readout_x}" y="{bot_bar_y + 9.5:.1f}" text-anchor="end" fill="#9af0ff" font-size="13" font-weight="700">{pro["qps"]:.1f} QPS</text>\n'
            f'  <text class="mono" x="{delta_x}" y="{mid_y + 6:.1f}" text-anchor="end" fill="#9af0ff" font-size="17" font-weight="700">{escape(delta_txt)}</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(t["upgrade_aria"])}</title>
  <desc id="desc">{escape(t["upgrade_desc"])}</desc>
{defs_block(lang)}
{frame_shell(height)}

  <text class="mono" x="44" y="38" fill="#9af0ff" font-size="11" font-weight="600" letter-spacing="1.6">{escape(t["upgrade_kicker"])}</text>
  <text x="44" y="64" fill="#f5f5f7" font-size="21" font-weight="700">{escape(t["upgrade_title"])}</text>
  <text class="mono" x="44" y="86" fill="#7e818a" font-size="12">{escape(t["upgrade_meta"])}</text>
{legend_svg}

  <line x1="44" y1="106" x2="{W - 44}" y2="106" stroke="#ffffff" stroke-opacity=".08"/>

{chr(10).join(body)}

  <line x1="44" y1="308" x2="{W - 44}" y2="308" stroke="#ffffff" stroke-opacity=".08"/>
  <text class="mono" x="44" y="336" fill="#7e818a" font-size="11.5">{escape(t["upgrade_footer"])}</text>
  <circle class="pulse d4" cx="{W - 48}" cy="332" r="4" fill="#76b900"/>
</svg>
"""


def render_sahi(sahi: dict, lang: str) -> str:
    t = TEXT[lang]
    height = 528
    base_scheme = sahi["schemes"]["ultralytics-sahi"]
    pro_dyn = sahi["schemes"]["pro-py-sahi-dynamic-if2"]
    pro_b1 = sahi["schemes"]["pro-py-sahi-static-if1"]
    pro_cpp = sahi["schemes"]["pro-cpp-sahi-dynamic-if2"]
    box_match = sahi["box_match_vs_official_sahi"]["dynamic"]

    max_ms = max(base_scheme["by_resolution"][r]["mean_ms"] for r in SAHI_RESOLUTIONS)

    track_x = 224
    track_w = 576
    bar_h = 10
    bar_gap = 12
    readout_x = 1044
    delta_x = 1156

    if lang == "zh":
        legend_items = [
            (832, "#646770", t["sahi_leg_base"]),
            (1054, "url(#pro)", t["sahi_leg_pro"]),
        ]
    else:
        legend_items = [
            (824, "#646770", t["sahi_leg_base"]),
            (1068, "url(#pro)", t["sahi_leg_pro"]),
        ]
    legend_svg = "\n".join(
        f'  <rect x="{lx}" y="29" width="9" height="9" rx="2" fill="{lfill}"/>'
        f'<text x="{lx + 15}" y="38" fill="#b4b6be" font-size="12" font-weight="500">{escape(llabel)}</text>'
        for lx, lfill, llabel in legend_items
    )

    row_specs = []
    for res in SAHI_RESOLUTIONS:
        b = base_scheme["by_resolution"][res]
        p = pro_dyn["by_resolution"][res]
        res_label = res.replace("x", " × ")
        row_specs.append(
            (
                res_label,
                t["sahi_img_unit"].format(n=b["count"]),
                b["mean_ms"],
                b["fps"],
                p["mean_ms"],
                p["fps"],
                b["mean_ms"] / p["mean_ms"],
                False,
            )
        )
    row_specs.append(
        (
            t["sahi_overall"],
            t["sahi_overall_sub"],
            base_scheme["overall"]["mean_ms"],
            base_scheme["overall"]["fps"],
            pro_dyn["overall"]["mean_ms"],
            pro_dyn["overall"]["fps"],
            pro_dyn["overall"]["speedup_vs_ultralytics"],
            True,
        )
    )

    rows = []
    y0 = 122
    row_h = 64
    row_gap = 6
    for i, (label, sub, b_ms, b_fps, p_ms, p_fps, speedup, is_overall) in enumerate(row_specs):
        ry = y0 + i * (row_h + row_gap)
        if is_overall:
            ry += 6
            rows.append(
                f'  <rect x="34" y="{ry}" width="{W - 68}" height="{row_h}" rx="12" fill="#9af0ff" fill-opacity=".038" stroke="#9af0ff" stroke-opacity=".16"/>'
                f'\n  <rect x="34" y="{ry + 10}" width="3" height="{row_h - 20}" rx="1.5" fill="url(#pro)"/>'
            )

        top_bar_y = ry + 16
        bot_bar_y = top_bar_y + bar_h + bar_gap
        mid_y = ry + row_h / 2
        bw = bar_w(b_ms, max_ms, track_w, min_w=8.0)
        pw = bar_w(p_ms, max_ms, track_w, min_w=10.0)
        d0 = f" d{i}" if i else ""
        d1 = f" d{min(i + 1, 4)}"

        label_fill = "#9af0ff" if is_overall else "#f5f5f7"
        rows.append(
            f'  <text x="48" y="{ry + 28}" fill="{label_fill}" font-size="14" font-weight="600">{escape(label)}</text>\n'
            f'  <text class="mono" x="48" y="{ry + 46}" fill="#7e818a" font-size="11.5">{escape(sub)}</text>\n'
            f'  <rect x="{track_x}" y="{top_bar_y}" width="{track_w}" height="{bar_h}" rx="5" fill="#ffffff" fill-opacity=".05"/>\n'
            f'  <rect class="bar{d0}" x="{track_x}" y="{top_bar_y}" width="{bw}" height="{bar_h}" rx="5" fill="url(#baseline)"/>\n'
            f'  <text class="mono" x="{readout_x}" y="{top_bar_y + 9:.1f}" text-anchor="end" fill="#b4b6be" font-size="12">{b_ms:.2f} ms · {b_fps:.1f} FPS</text>\n'
            f'  <rect x="{track_x}" y="{bot_bar_y}" width="{track_w}" height="{bar_h}" rx="5" fill="#ffffff" fill-opacity=".05"/>\n'
            f'  <rect class="bar{d1}" x="{track_x}" y="{bot_bar_y}" width="{pw}" height="{bar_h}" rx="5" fill="url(#pro)"/>\n'
            f'  <text class="mono" x="{readout_x}" y="{bot_bar_y + 9:.1f}" text-anchor="end" fill="#9af0ff" font-size="12.5" font-weight="700">{p_ms:.2f} ms · {p_fps:.1f} FPS</text>\n'
            f'  <text class="mono" x="{delta_x}" y="{mid_y + 5:.1f}" text-anchor="end" fill="#9af0ff" font-size="15.5" font-weight="700">{speedup:.2f}×</text>'
        )

    # Bottom 4-cell hairline accuracy strip
    strip_y = 414
    strip_h = 48
    strip_x = 44
    strip_w = W - 88
    cell_w = strip_w / 4
    ap50_p = pro_dyn["accuracy"]["AP50"]
    ap50_b = base_scheme["accuracy"]["AP50"]
    ap5095_p = pro_dyn["accuracy"]["AP50_95"]
    ap5095_b = base_scheme["accuracy"]["AP50_95"]
    match_pct = box_match["match_rate_vs_ref"] * 100.0
    mean_iou = box_match["mean_iou"]

    acc_cells = [
        ("AP50", f"{ap50_p:.4f}", f"vs {ap50_b:.4f}", "#9af0ff"),
        ("AP50:95", f"{ap5095_p:.4f}", f"vs {ap5095_b:.4f}", "#9af0ff"),
        (t["sahi_box_match"], f"{match_pct:.2f}%", "", "#76b900"),
        ("Mean IoU", f"{mean_iou:.4f}", "", "#76b900"),
    ]
    acc_svg = [
        f'  <rect x="{strip_x}" y="{strip_y}" width="{strip_w}" height="{strip_h}" rx="12" fill="#ffffff" fill-opacity=".02" stroke="#ffffff" stroke-opacity=".08"/>'
    ]
    for ci, (k_txt, val_txt, vs_txt, val_color) in enumerate(acc_cells):
        cx = strip_x + ci * cell_w + cell_w / 2
        if ci > 0:
            vx = strip_x + ci * cell_w
            acc_svg.append(f'  <line x1="{vx:.1f}" y1="{strip_y}" x2="{vx:.1f}" y2="{strip_y + strip_h}" stroke="#ffffff" stroke-opacity=".08"/>')
        vs_part = f' <tspan fill="#7e818a" font-weight="500">{escape(vs_txt)}</tspan>' if vs_txt else ""
        acc_svg.append(
            f'  <text class="mono" x="{cx:.1f}" y="{strip_y + 29}" text-anchor="middle" fill="#b4b6be" font-size="12.5">'
            f'{escape(k_txt)}: <tspan fill="{val_color}" font-weight="700">{escape(val_txt)}</tspan>{vs_part}</text>'
        )

    footer_txt = t["sahi_footer"].format(
        b1_ms=pro_b1["overall"]["mean_ms"],
        b1_x=pro_b1["overall"]["speedup_vs_ultralytics"],
        cpp_ms=pro_cpp["overall"]["mean_ms"],
        cpp_x=pro_cpp["overall"]["speedup_vs_ultralytics"],
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(t["sahi_aria"])}</title>
  <desc id="desc">{escape(t["sahi_desc"])}</desc>
{defs_block(lang)}
{frame_shell(height)}

  <text class="mono" x="44" y="38" fill="#9af0ff" font-size="11" font-weight="600" letter-spacing="1.6">{escape(t["sahi_kicker"])}</text>
  <text x="44" y="64" fill="#f5f5f7" font-size="21" font-weight="700">{escape(t["sahi_title"])}</text>
  <text class="mono" x="44" y="86" fill="#7e818a" font-size="12">{escape(t["sahi_meta"])}</text>
{legend_svg}

  <line x1="44" y1="106" x2="{W - 44}" y2="106" stroke="#ffffff" stroke-opacity=".08"/>

{chr(10).join(rows)}

{chr(10).join(acc_svg)}

  <line x1="44" y1="480" x2="{W - 44}" y2="480" stroke="#ffffff" stroke-opacity=".08"/>
  <text class="mono" x="44" y="506" fill="#7e818a" font-size="11.5">{escape(footer_txt)}</text>
  <circle class="pulse d4" cx="{W - 48}" cy="502" r="4" fill="#76b900"/>
</svg>
"""


def main() -> int:
    throughput = load_throughput()
    sahi = load_sahi()
    ASSETS.mkdir(parents=True, exist_ok=True)

    for lang in ("en", "zh"):
        for name, content in (
            (f"benchmark-compare.{lang}.svg", render_ladder(throughput, lang)),
            (f"performance.{lang}.svg", render_upgrade(throughput, lang)),
            (f"sahi-compare.{lang}.svg", render_sahi(sahi, lang)),
        ):
            path = ASSETS / name
            path.write_text(content, encoding="utf-8")
            print(f"wrote {path.name}")

    snapshot = {
        "ladder_detect": {k: throughput["detect"][k] for k in LADDER},
        "ladder_segment": {k: throughput["segment"][k] for k in LADDER},
        "upgrade": {task: {k: throughput[task][k] for k in UPGRADE} for task in TASKS},
        "sahi_overall": {
            "ultralytics": sahi["schemes"]["ultralytics-sahi"]["overall"],
            "pro_py_b1_if1": sahi["schemes"]["pro-py-sahi-static-if1"]["overall"],
            "pro_py_mb4_if2": sahi["schemes"]["pro-py-sahi-dynamic-if2"]["overall"],
            "pro_cpp_mb4_if2": sahi["schemes"]["pro-cpp-sahi-dynamic-if2"]["overall"],
        },
    }
    (ASSETS / "benchmark-compare.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
