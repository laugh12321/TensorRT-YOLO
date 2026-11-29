"""Render the bilingual benchmark GIF and static PNG from measured results.

Reads benchmarks/results/summary.json (+ export.json/environment.json) and
writes assets/readme/benchmark-compare.{en,zh}.gif|png. The first GIF frame is
the completed chart so the image stays readable when animation is not played.
"""

import json
import math
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import LABELS, RESULTS_DIR, SCHEMES, read_json

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "readme"
W, H = 1200, 630
S = 2
FPS = 15

BG_TOP = (18, 18, 20)
BG_BOTTOM = (0, 0, 0)
CARD_BG = (23, 24, 27)
CARD_BORDER = (43, 45, 51)
TEXT = (245, 245, 247)
MUTED = (134, 134, 139)
FAINT = (91, 94, 102)
ACCENTS = {
    "ultralytics": (61, 211, 255),
    "tensorrt-alpha": (118, 185, 0),
    "tensorrt-yolo": (75, 141, 255),
}

FONT_DIR = Path(r"C:\Windows\Fonts")
LATIN = {
    "bold": FONT_DIR / "segoeuib.ttf",
    "semibold": FONT_DIR / "seguisb.ttf",
    "regular": FONT_DIR / "segoeui.ttf",
    "mono": FONT_DIR / "consola.ttf",
    "mono_bold": FONT_DIR / "consolab.ttf",
}
CJK = {
    "bold": FONT_DIR / "msyhbd.ttc",
    "regular": FONT_DIR / "msyh.ttc",
}

TEXT_STRINGS = {
    "en": {
        "title": "YOLO11n end-to-end inference latency",
        "subtitle": "Preprocess + inference + postprocess, FP16, batch 1, 640×640",
        "qps": "qps",
        "e2e": "end-to-end",
        "baseline": "baseline",
        "delta_lat": "{:+.1f}% lower latency",
        "pre": "Preprocess",
        "infer": "Inference",
        "post": "Postprocess",
        "gpu": "GPU pipeline",
        "cpu": "CPU wall",
        "merged": "Official profiler reports GPU / CPU split; stages merged.",
        "footer": "RTX 2080 Ti · 5 rounds × 1000 frames · warmup 100",
        "note": "Results vary with hardware and software versions.",
        "missing": "not available in this run",
    },
    "zh": {
        "title": "YOLO11n 端到端推理延迟对比",
        "subtitle": "预处理 + 推理 + 后处理，FP16，batch 1，640×640",
        "qps": "qps",
        "e2e": "端到端",
        "baseline": "基线",
        "delta_lat": "延迟降低 {:+.1f}%",
        "pre": "预处理",
        "infer": "推理",
        "post": "后处理",
        "gpu": "GPU 流水线",
        "cpu": "CPU 墙钟",
        "merged": "官方 profiler 仅提供 GPU / CPU 拆分，各阶段合并。",
        "footer": "RTX 2080 Ti · 5 轮 × 1000 帧 · 预热 100 次",
        "note": "结果随硬件和软件版本变化。",
        "missing": "本次未完成测量",
    },
}


def font(lang, role, size):
    path = CJK[role] if lang == "zh" and role in CJK else LATIN[role]
    if path.suffix == ".ttc":
        return ImageFont.truetype(str(path), size * S, index=0)
    return ImageFont.truetype(str(path), size * S)


CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class Canvas:
    def __init__(self):
        self.img = Image.new("RGB", (W * S, H * S), BG_BOTTOM)
        self.draw = ImageDraw.Draw(self.img)
        for y in range(H * S):
            t = y / (H * S - 1)
            color = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t) for i in range(3))
            self.draw.line([(0, y), (W * S, y)], fill=color)
        self.draw = ImageDraw.Draw(self.img)

    def round_rect(self, x, y, w, h, r, fill, outline=None, width=1):
        self.draw.rounded_rectangle(
            [x * S, y * S, (x + w) * S, (y + h) * S],
            radius=r * S, fill=fill, outline=outline, width=width * S,
        )

    def text(self, x, y, s, size, color, lang, role="regular", anchor="la"):
        if lang == "zh" and CJK_RE.search(s) and role not in CJK:
            role = "bold" if role in ("bold", "semibold", "mono_bold") else "regular"
        self.draw.text((x * S, y * S), s, font=font(lang, role, size), fill=color, anchor=anchor)

    def bar(self, x, y, w, h, fill, progress=1.0, track=(38, 40, 46)):
        self.draw.rounded_rectangle(
            [x * S, y * S, (x + w) * S, (y + h) * S],
            radius=h * S / 2, fill=track,
        )
        filled = max(0.0, min(1.0, progress)) * w
        if filled >= 1.0:
            self.draw.rounded_rectangle(
                [x * S, y * S, (x + filled) * S, (y + h) * S],
                radius=h * S / 2, fill=fill,
            )

    def line(self, x1, y1, x2, y2, color, width=1):
        self.draw.line([x1 * S, y1 * S, x2 * S, y2 * S], fill=color, width=width * S)

    def out(self):
        return self.img.resize((W, H), Image.LANCZOS)


def load_data():
    summary = read_json(RESULTS_DIR / "summary.json")
    export = read_json(RESULTS_DIR / "export.json") if (RESULTS_DIR / "export.json").exists() else {}
    env = read_json(RESULTS_DIR / "environment.json") if (RESULTS_DIR / "environment.json").exists() else {}
    return summary, export, env


def scheme_meta(summary, export, env):
    versions = {
        "ultralytics": "Ultralytics " + str(env.get("packages", {}).get("ultralytics", "")),
        "tensorrt-alpha": "TensorRT-Alpha " + str(env.get("tensorrt_alpha_commit", ""))[:7],
        "tensorrt-yolo": "TensorRT-YOLO 6.4 " + str(env.get("tensorrt_yolo_commit", ""))[:7],
    }
    return versions


def stage_rows(scheme, entry, lang):
    t = TEXT_STRINGS[lang]
    stages = entry.get("stage_ms", {}) if entry else {}
    if scheme == "tensorrt-yolo":
        rows = [
            (t["gpu"], stages.get("gpu_pipeline")),
            (t["cpu"], stages.get("cpu_pipeline")),
        ]
        return rows, t["merged"]
    rows = [
        (t["pre"], stages.get("preprocess")),
        (t["infer"], stages.get("inference")),
        (t["post"], stages.get("postprocess")),
    ]
    return rows, None


def draw_frame(summary, versions, lang, progress):
    """progress maps scheme -> 0..1 for bars/numbers."""
    t = TEXT_STRINGS[lang]
    c = Canvas()

    c.text(40, 30, t["title"], 31, TEXT, lang, "bold")
    c.text(40, 78, t["subtitle"], 14, MUTED, lang)

    card_w, card_h, gap = 360, 392, 20
    x0 = (W - (card_w * 3 + gap * 2)) / 2
    y0 = 116

    all_stage_values = []
    for scheme in SCHEMES:
        entry = summary["schemes"].get(scheme)
        if not entry:
            continue
        rows, _ = stage_rows(scheme, entry, lang)
        all_stage_values += [v for _, v in rows if v]
    max_stage = max(all_stage_values) if all_stage_values else 1.0

    baseline = summary["schemes"].get("ultralytics")
    for idx, scheme in enumerate(SCHEMES):
        x = x0 + idx * (card_w + gap)
        accent = ACCENTS[scheme]
        c.round_rect(x, y0, card_w, card_h, 18, CARD_BG, CARD_BORDER, 1)
        c.line(x + 24, y0 + 72, x + card_w - 24, y0 + 72, (36, 38, 44))

        c.text(x + 24, y0 + 22, LABELS[scheme], 21, TEXT, lang, "bold")
        c.text(x + 24, y0 + 51, versions[scheme], 11, MUTED, lang, "mono")

        entry = summary["schemes"].get(scheme)
        p = progress.get(scheme, 1.0) if entry else 1.0
        if not entry:
            c.text(x + 24, y0 + 110, t["missing"], 13, MUTED, lang)
            continue

        qps = entry["qps"] * p
        c.text(x + 24, y0 + 88, f"{qps:,.1f}", 44, TEXT, lang, "mono_bold")
        qps_w = c.draw.textlength(f"{qps:,.1f}", font=font(lang, "mono_bold", 44)) / S
        c.text(x + 24 + qps_w + 8, y0 + 114, t["qps"], 13, MUTED, lang, "mono")

        c.text(x + 24, y0 + 150, f"{entry['mean_ms'] * p:.2f} ms {t['e2e']}", 12, MUTED, lang, "mono")

        if scheme == "ultralytics":
            c.text(x + card_w - 24, y0 + 150, t["baseline"], 11, accent, lang, "semibold", anchor="ra")
        else:
            delta = -entry.get("delta_ms_pct", 0.0) * p
            color = (61, 211, 255) if delta >= 0 else (255, 138, 128)
            c.text(x + card_w - 24, y0 + 150, t["delta_lat"].format(delta),
                   11, color, lang, "semibold", anchor="ra")

        rows, note = stage_rows(scheme, entry, lang)
        bar_x = x + 24
        bar_w = card_w - 48
        row_y = y0 + 190
        for label, value in rows:
            c.text(bar_x, row_y, label, 11, MUTED, lang)
            if value:
                c.text(bar_x + bar_w, row_y, f"{value * p:.2f} ms", 11, TEXT, lang, "mono", anchor="ra")
            c.bar(bar_x, row_y + 18, bar_w, 10, accent,
                  progress=(value / max_stage * p) if value else 0.0)
            row_y += 54
        if note:
            c.text(bar_x, row_y + 2, note, 9, FAINT, lang)

    c.line(40, 548, W - 40, 548, (36, 38, 44))
    c.text(40, 560, t["footer"], 12, MUTED, lang, "mono")
    c.text(W - 40, 560, t["note"], 12, MUTED, lang, anchor="ra")
    return c.out()


def ease(p):
    return 1 - (1 - p) ** 3


def main():
    summary, export, env = load_data()
    versions = scheme_meta(summary, export, env)
    ASSETS.mkdir(parents=True, exist_ok=True)

    final = {s: 1.0 for s in SCHEMES}
    for lang in ("en", "zh"):
        static = draw_frame(summary, versions, lang, final)
        static_path = ASSETS / f"benchmark-compare.{lang}.png"
        static.save(static_path, optimize=True)

        frames = []
        hold = 10
        frames += [static] * hold
        frames.append(draw_frame(summary, versions, lang, {s: 0.0 for s in SCHEMES}))
        build = 12
        for i, scheme in enumerate(SCHEMES):
            for k in range(1, build + 1):
                p = {s: (1.0 if j < i else 0.0) for j, s in enumerate(SCHEMES)}
                p[scheme] = ease(k / build)
                frames.append(draw_frame(summary, versions, lang, p))
        frames += [static] * 18

        palette_frames = [f.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG)
                          for f in frames]
        gif_path = ASSETS / f"benchmark-compare.{lang}.gif"
        palette_frames[0].save(
            gif_path, save_all=True, append_images=palette_frames[1:],
            duration=int(1000 / FPS), loop=0, optimize=True, disposal=1,
        )
        print(f"wrote {static_path.name} and {gif_path.name} ({len(frames)} frames, "
              f"{gif_path.stat().st_size / 1e6:.2f} MB)")

    # machine-readable snapshot used by the README tables
    table = {"schemes": {}}
    for scheme in SCHEMES:
        entry = summary["schemes"].get(scheme)
        if not entry:
            table["schemes"][scheme] = {"status": "missing"}
            continue
        table["schemes"][scheme] = {
            "version": versions[scheme],
            "mean_ms": entry["mean_ms"],
            "qps": entry["qps"],
            "sd_ms": entry["sd_round_ms"],
            "min_ms": entry["min_round_ms"],
            "max_ms": entry["max_round_ms"],
            "delta_lat_pct": -entry["delta_ms_pct"],
            "stage_ms": entry["stage_ms"],
        }
    (ASSETS / "benchmark-compare.json").write_text(
        json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
