"""Render bilingual README benchmark SVGs from throughput-summary.json.

1. benchmark-compare.{en,zh}.svg — Detect ladder:
   Ultralytics → Alpha → Community → Professional dual-frame
2. performance.{en,zh}.svg — Community → Professional dual-frame
   for Detect and Segment (kept for optional edition detail)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

BENCHMARKS = Path(__file__).resolve().parents[1]
SUMMARY = BENCHMARKS / "throughput-summary.json"
ASSETS = BENCHMARKS.parent / "assets" / "readme"

W = 1200
TASKS = ("detect", "segment")
LADDER = ("ultralytics", "tensorrt-alpha", "community", "pro")
UPGRADE = ("community", "pro")

# Layout — ladder
LADDER_H = 440
LADDER_BAR_H = 34
LADDER_BAR_GAP = 20
LADDER_BADGE_W = 112
LADDER_BADGE_H = 36
LADDER_Y0 = 118
# Left labels match the README table; EN names are longer so the track shifts right.
LADDER_LAYOUT = {
    "zh": {"track_x": 300, "track_w": 640, "badge_x": 968},
    "en": {"track_x": 370, "track_w": 570, "badge_x": 968},
}

# Layout — upgrade (two task groups)
UPGRADE_H = 430
UPGRADE_TRACK_X = 190
UPGRADE_TRACK_W = 760
UPGRADE_BAR_H = 28
UPGRADE_BAR_GAP = 12
UPGRADE_BADGE_X = 1056
UPGRADE_BADGE_W = 100
UPGRADE_BADGE_H = 40

# Ladder left labels — keep in sync with README performance table scheme column.
LABELS = {
    "en": {
        "ultralytics": "Ultralytics (TensorRT engine)",
        "tensorrt-alpha": "TensorRT-Alpha",
        "community": "TensorRT-YOLO Community",
        "pro": "TensorRT-YOLO Professional (dual-frame)",
    },
    "zh": {
        "ultralytics": "Ultralytics（TensorRT engine）",
        "tensorrt-alpha": "TensorRT-Alpha",
        "community": "TensorRT-YOLO 社区版",
        "pro": "TensorRT-YOLO 专业版（双帧）",
    },
}
# Compact names for the optional Community → Professional legend only.
LEGEND_LABELS = {
    "en": {
        "community": "Community 6.4",
        "pro": "Professional · dual-frame",
    },
    "zh": {
        "community": "社区版 6.4",
        "pro": "专业版 · 双帧流水线",
    },
}
FILLS = {
    "ultralytics": "url(#baseline)",
    "tensorrt-alpha": "url(#alpha)",
    "community": "url(#community)",
    "pro": "url(#pro)",
}
# End-stops used for legend dots / badge strokes — keep community navy vs pro cyan distinct.
DOTS = {
    "ultralytics": "#86868b",
    "tensorrt-alpha": "#76B900",
    "community": "#3dd3ff",
    "pro": "#9af0ff",
}
BADGE_FILL = {
    "ultralytics": "#86868b",
    "tensorrt-alpha": "#76B900",
    "community": "#0074d9",
    "pro": "#00b7e8",
}

TEXT = {
    "en": {
        "ladder_title": "YOLO11n Detect end-to-end throughput",
        "ladder_subtitle": "Preprocess + inference + postprocess · FP16 · batch = 1 · 640 × 640 · higher is better",
        "ladder_footer": "Warmup 300 · 5 rounds × 1000 frames · mean QPS (1000 / mean ms) · RTX 4090 locked · all TensorRT engines",
        "ladder_note": "Ultralytics is official engine export + predict, not .pt. Last bar is Professional dual-frame; numbers match the table below.",
        "ladder_aria": "Detect throughput ladder from Ultralytics to Professional dual-frame",
        "ladder_desc": "Measured wall-clock Detect QPS for four TensorRT deployment paths: Ultralytics engine, TensorRT-Alpha, Community, and Professional dual-frame.",
        "upgrade_title": "Community → Professional throughput",
        "upgrade_subtitle": "YOLO11n · RTX 4090 locked · FP16 · batch = 1 · 640 × 640 · higher is better",
        "upgrade_detect": "Detect",
        "upgrade_segment": "Segment",
        "upgrade_footer": "Warmup 300 · 5 rounds × 1000 frames · mean QPS (1000 / mean ms) · CUDA Graph enabled",
        "upgrade_note": "Gain is Community sync → Professional dual-frame. Results vary by system and workload.",
        "upgrade_aria": "Community versus Professional Detect and Segment throughput",
        "upgrade_desc": "Measured wall-clock QPS for Community and Professional dual-frame on Detect and Segment.",
        "baseline": "baseline",
        "delta": "{:+.1f}%",
        "qps_unit": "qps",
    },
    "zh": {
        "ladder_title": "YOLO11n Detect 端到端吞吐",
        "ladder_subtitle": "预处理 + 推理 + 后处理 · FP16 · batch = 1 · 640 × 640 · 越高越好",
        "ladder_footer": "预热 300 次 · 5 轮 × 1000 帧 · 平均 QPS（1000 / 均值 ms）· RTX 4090 锁频 · 均为 TensorRT engine",
        "ladder_note": "Ultralytics 为官方 engine 导出 + predict，非 .pt。末档为专业版双帧；数值与下表一致。",
        "ladder_aria": "从 Ultralytics 到专业版双帧的 Detect 吞吐阶梯",
        "ladder_desc": "实测四条 TensorRT 部署路径的 Detect 墙钟 QPS：Ultralytics engine、TensorRT-Alpha、社区版与专业版双帧。",
        "upgrade_title": "社区版 → 专业版吞吐",
        "upgrade_subtitle": "YOLO11n · RTX 4090 锁频 · FP16 · batch = 1 · 640 × 640 · 越高越好",
        "upgrade_detect": "目标检测",
        "upgrade_segment": "实例分割",
        "upgrade_footer": "预热 300 次 · 5 轮 × 1000 帧 · 平均 QPS（1000 / 均值 ms）· CUDA Graph 开启",
        "upgrade_note": "提升为社区版同步 → 专业版双帧。性能会随硬件、软件版本与输入变化。",
        "upgrade_aria": "社区版与专业版 Detect、Segment 吞吐对比",
        "upgrade_desc": "实测社区版与专业版双帧流水线在检测与分割上的墙钟 QPS。",
        "baseline": "基线",
        "delta": "{:+.1f}%",
        "qps_unit": "qps",
    },
}


def load_data():
    raw = json.loads(SUMMARY.read_text(encoding="utf-8"))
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
                "delta_vs_ultra": 0.0,
                "delta_vs_community": None,
            },
            "tensorrt-alpha": {
                "qps": alpha_qps,
                "mean_ms": block["alpha"]["mean_frame_ms"],
                "delta_vs_ultra": (alpha_qps / ultra_qps - 1) * 100,
                "delta_vs_community": None,
            },
            "community": {
                "qps": community_qps,
                "mean_ms": block["oss"]["mean_frame_ms"],
                "delta_vs_ultra": (community_qps / ultra_qps - 1) * 100,
                "delta_vs_community": 0.0,
            },
            "pro": {
                "qps": pro_qps,
                "mean_ms": block["pro-if2"]["mean_frame_ms"],
                "delta_vs_ultra": (pro_qps / ultra_qps - 1) * 100,
                "delta_vs_community": (pro_qps / community_qps - 1) * 100,
            },
        }
    return out


def svg_font(lang: str) -> str:
    if lang == "zh":
        return 'Inter,"PingFang SC","Microsoft YaHei","Segoe UI",sans-serif'
    return 'Inter,"Segoe UI",Arial,sans-serif'


def defs_block(font: str) -> str:
    # Community: brand blue. Pro: brighter cyan — keep them separable side by side.
    return f"""  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#121212"/><stop offset="1" stop-color="#000"/></linearGradient>
    <linearGradient id="baseline" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#5b5b60"/><stop offset="1" stop-color="#86868b"/></linearGradient>
    <linearGradient id="alpha" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#5a8f00"/><stop offset="1" stop-color="#76B900"/></linearGradient>
    <linearGradient id="community" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#0074d9"/><stop offset="1" stop-color="#3dd3ff"/></linearGradient>
    <linearGradient id="pro" x1="0" y1="0" x2="1" y2="0"><stop stop-color="#12c8f5"/><stop offset="1" stop-color="#9af0ff"/></linearGradient>
    <style>
      text{{font-family:{font}}}.bar{{transform-box:fill-box;transform-origin:left center;animation:grow 1.1s cubic-bezier(.22,1,.36,1) both}}.d1{{animation-delay:.12s}}.d2{{animation-delay:.24s}}.d3{{animation-delay:.36s}}.d4{{animation-delay:.48s}}.pulse{{animation:pulse 2.4s ease-in-out infinite}}
      @keyframes grow{{from{{transform:scaleX(0)}}}}@keyframes pulse{{50%{{opacity:.45}}}}@media(prefers-reduced-motion:reduce){{.bar,.pulse{{animation:none}}}}
    </style>
  </defs>"""


def legend_row(keys: tuple[str, ...], lang: str, y: int = 112, gap: int = 200) -> str:
    parts = []
    x = 48
    for key in keys:
        label = LEGEND_LABELS[lang].get(key, LABELS[lang][key])
        parts.append(
            f'<circle cx="{x + 8}" cy="{y}" r="5" fill="{DOTS[key]}"/>'
            f'<text x="{x + 22}" y="{y + 5}" fill="#c7c7cb" font-size="12">{escape(label)}</text>'
        )
        x += gap
    return "".join(parts)


def bar_width(value: float, maximum: float, track_w: int) -> float:
    return round(track_w * (value / maximum), 1)


def render_ladder(data: dict, lang: str) -> str:
    t = TEXT[lang]
    schemes = data["detect"]
    font = svg_font(lang)
    layout = LADDER_LAYOUT[lang]
    track_x = layout["track_x"]
    track_w = layout["track_w"]
    badge_x = layout["badge_x"]
    maximum = max(schemes[k]["qps"] for k in LADDER)
    rows = []
    for index, key in enumerate(LADDER):
        entry = schemes[key]
        width = bar_width(entry["qps"], maximum, track_w)
        y = LADDER_Y0 + index * (LADDER_BAR_H + LADDER_BAR_GAP)
        delay = f" d{index}" if index else ""
        value_text = f'{entry["qps"]:.1f} {t["qps_unit"]}'
        text_x = track_x + max(width - 10, 10)
        if key == "ultralytics":
            badge = t["baseline"]
        else:
            badge = t["delta"].format(entry["delta_vs_ultra"])
        label_y = y + 22
        label_size = 12 if lang == "en" else 13
        rows.append(
            f"""  <text x="48" y="{label_y}" fill="#f5f5f7" font-size="{label_size}" font-weight="650">{escape(LABELS[lang][key])}</text>
  <rect x="{track_x}" y="{y}" width="{track_w}" height="{LADDER_BAR_H}" rx="9" fill="#fff" fill-opacity=".045"/>
  <rect class="bar{delay}" x="{track_x}" y="{y}" width="{width}" height="{LADDER_BAR_H}" rx="9" fill="{FILLS[key]}"/>
  <text x="{text_x}" y="{label_y}" text-anchor="end" fill="#fff" font-size="13" font-weight="700">{escape(value_text)}</text>
  <rect x="{badge_x}" y="{y - 2}" width="{LADDER_BADGE_W}" height="{LADDER_BADGE_H}" rx="18" fill="{BADGE_FILL[key]}" fill-opacity=".16" stroke="{DOTS[key]}" stroke-opacity=".4"/>
  <text x="{badge_x + LADDER_BADGE_W / 2}" y="{label_y}" text-anchor="middle" fill="{DOTS[key]}" font-size="14" font-weight="800">{escape(badge)}</text>"""
        )

    last_bar_bottom = LADDER_Y0 + 4 * LADDER_BAR_H + 3 * LADDER_BAR_GAP
    rule_y = last_bar_bottom + 36
    footer_y = rule_y + 28
    note_y = footer_y + 22

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{LADDER_H}" viewBox="0 0 {W} {LADDER_H}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(t["ladder_aria"])}</title>
  <desc id="desc">{escape(t["ladder_desc"])}</desc>
{defs_block(font)}
  <rect width="{W}" height="{LADDER_H}" rx="24" fill="url(#bg)"/>
  <circle cx="1140" cy="20" r="190" fill="#0074d9" opacity=".08"/>
  <text x="48" y="48" fill="#f5f5f7" font-size="27" font-weight="800">{escape(t["ladder_title"])}</text>
  <text x="48" y="76" fill="#86868b" font-size="14">{escape(t["ladder_subtitle"])}</text>

{chr(10).join(rows)}

  <line x1="48" y1="{rule_y}" x2="1152" y2="{rule_y}" stroke="#fff" stroke-opacity=".08"/>
  <text x="48" y="{footer_y}" fill="#86868b" font-size="12">{escape(t["ladder_footer"])}</text>
  <text x="48" y="{note_y}" fill="#5f5f64" font-size="11">{escape(t["ladder_note"])}</text>
  <circle class="pulse d3" cx="1147" cy="{note_y - 5}" r="5" fill="#76B900"/>
</svg>
"""


def render_upgrade_task(schemes: dict, y0: int, delay_base: int, t: dict, lang: str) -> tuple[list[str], float]:
    maximum = max(schemes[k]["qps"] for k in UPGRADE)
    parts = []
    for index, key in enumerate(UPGRADE):
        entry = schemes[key]
        width = bar_width(entry["qps"], maximum, UPGRADE_TRACK_W)
        y = y0 + index * (UPGRADE_BAR_H + UPGRADE_BAR_GAP)
        delay_i = delay_base + index
        delay = f" d{delay_i}" if delay_i else ""
        value_text = f'{entry["qps"]:.1f} {t["qps_unit"]}'
        text_x = UPGRADE_TRACK_X + max(width - 8, 8)
        parts.extend(
            [
                f'  <rect x="{UPGRADE_TRACK_X}" y="{y}" width="{UPGRADE_TRACK_W}" height="{UPGRADE_BAR_H}" rx="8" fill="#fff" fill-opacity=".045"/>',
                f'  <rect class="bar{delay}" x="{UPGRADE_TRACK_X}" y="{y}" width="{width}" height="{UPGRADE_BAR_H}" rx="8" fill="{FILLS[key]}"/>',
                f'  <text x="{text_x}" y="{y + 20}" text-anchor="end" fill="#fff" font-size="12" font-weight="700">{escape(value_text)}</text>',
            ]
        )
    group_h = 2 * UPGRADE_BAR_H + UPGRADE_BAR_GAP
    badge_y = y0 + group_h / 2 - UPGRADE_BADGE_H / 2
    badge = t["delta"].format(schemes["pro"]["delta_vs_community"])
    parts.extend(
        [
            f'  <rect x="{UPGRADE_BADGE_X}" y="{badge_y:.0f}" width="{UPGRADE_BADGE_W}" height="{UPGRADE_BADGE_H}" rx="20" fill="{BADGE_FILL["pro"]}" fill-opacity=".16" stroke="{DOTS["pro"]}" stroke-opacity=".4"/>',
            f'  <text x="{UPGRADE_BADGE_X + UPGRADE_BADGE_W / 2}" y="{badge_y + 26:.0f}" text-anchor="middle" fill="{DOTS["pro"]}" font-size="15" font-weight="800">{escape(badge)}</text>',
        ]
    )
    return parts, y0 + group_h / 2 + 6


def render_upgrade(data: dict, lang: str) -> str:
    t = TEXT[lang]
    font = svg_font(lang)
    detect_parts, detect_title_y = render_upgrade_task(data["detect"], 152, 0, t, lang)
    segment_parts, segment_title_y = render_upgrade_task(data["segment"], 262, 2, t, lang)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{UPGRADE_H}" viewBox="0 0 {W} {UPGRADE_H}" role="img" aria-labelledby="title desc">
  <title id="title">{escape(t["upgrade_aria"])}</title>
  <desc id="desc">{escape(t["upgrade_desc"])}</desc>
{defs_block(font)}
  <rect width="{W}" height="{UPGRADE_H}" rx="24" fill="url(#bg)"/>
  <circle cx="1140" cy="20" r="190" fill="#0074d9" opacity=".08"/>
  <text x="48" y="52" fill="#f5f5f7" font-size="27" font-weight="800">{escape(t["upgrade_title"])}</text>
  <text x="48" y="80" fill="#86868b" font-size="14">{escape(t["upgrade_subtitle"])}</text>
  {legend_row(UPGRADE, lang, y=112, gap=220)}

  <text x="48" y="{detect_title_y:.0f}" fill="#f5f5f7" font-size="18" font-weight="750">{escape(t["upgrade_detect"])}</text>
{chr(10).join(detect_parts)}

  <text x="48" y="{segment_title_y:.0f}" fill="#f5f5f7" font-size="18" font-weight="750">{escape(t["upgrade_segment"])}</text>
{chr(10).join(segment_parts)}

  <line x1="48" y1="350" x2="1152" y2="350" stroke="#fff" stroke-opacity=".08"/>
  <text x="48" y="378" fill="#86868b" font-size="12">{escape(t["upgrade_footer"])}</text>
  <text x="48" y="400" fill="#5f5f64" font-size="11">{escape(t["upgrade_note"])}</text>
  <circle class="pulse d4" cx="1147" cy="395" r="5" fill="#76B900"/>
</svg>
"""


def main():
    data = load_data()
    ASSETS.mkdir(parents=True, exist_ok=True)

    for lang in ("en", "zh"):
        path = ASSETS / f"benchmark-compare.{lang}.svg"
        path.write_text(render_ladder(data, lang), encoding="utf-8")
        print(f"wrote {path.name}")

        path = ASSETS / f"performance.{lang}.svg"
        path.write_text(render_upgrade(data, lang), encoding="utf-8")
        print(f"wrote {path.name}")

    snapshot = {
        "ladder_detect": {k: data["detect"][k] for k in LADDER},
        "upgrade": {task: {k: data[task][k] for k in UPGRADE} for task in TASKS},
    }
    (ASSETS / "benchmark-compare.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    sys.exit(main())
