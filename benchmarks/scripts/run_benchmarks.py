"""Run the full three-scheme benchmark: consistency gate, 5 rounds x 1000 frames.

Each round is a fresh OS process per scheme. Round order rotates to spread
thermal drift across schemes. Results land in benchmarks/results/.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import (
    BENCH_ROOT,
    DETECTIONS_DIR,
    ENGINES_DIR,
    IOU_TOL,
    ITERS,
    RAW_DIR,
    RESULTS_DIR,
    ROUNDS,
    SCHEMES,
    SCORE_TOL,
    WARMUP,
    compare_detections,
    environment,
    index_detections,
    read_json,
    write_json,
)

SCRIPTS = Path(__file__).resolve().parent
RUNNERS = {
    "ultralytics": SCRIPTS / "run_ultralytics.py",
    "tensorrt-alpha": SCRIPTS / "run_trt_alpha.py",
    "tensorrt-yolo": SCRIPTS / "run_trtyolo.py",
}
ENGINES = {
    "ultralytics": ENGINES_DIR / "ultralytics" / "yolo11n.engine",
    "tensorrt-alpha": ENGINES_DIR / "tensorrt-alpha" / "yolo11n.engine",
    "tensorrt-yolo": ENGINES_DIR / "tensorrt-yolo" / "yolo11n.engine",
}


def log_command(line):
    path = RESULTS_DIR / "commands.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_scheme(scheme, args, out_path, extra=()):
    cmd = [
        sys.executable, str(RUNNERS[scheme]),
        "--engine", str(ENGINES[scheme]),
        "--iters", str(args.iters),
        "--warmup", str(args.warmup),
        "--out", str(out_path),
        *extra,
    ]
    print("+", " ".join(cmd), flush=True)
    log_command(" ".join(cmd))
    return subprocess.run(cmd, text=True)


def check_consistency(args):
    DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    dumps = {}
    for scheme in SCHEMES:
        dump = DETECTIONS_DIR / f"{scheme}.json"
        tmp = RAW_DIR / f".check-{scheme}.json"
        proc = run_scheme(
            scheme, args, tmp,
            ["--check-only", "--dump", str(dump)],
        )
        if proc.returncode != 0:
            return {"ok": False, "error": f"{scheme} failed during consistency check"}, None
        dumps[scheme] = index_detections(read_json(dump))

    report = {"reference": "ultralytics", "score_tol": SCORE_TOL, "iou_tol": IOU_TOL, "schemes": {}}
    ok = True
    for scheme in SCHEMES:
        if scheme == "ultralytics":
            continue
        cmp = compare_detections(dumps["ultralytics"], dumps[scheme])
        report["schemes"][scheme] = cmp
        ok = ok and cmp["ok"]
    report["ok"] = ok
    write_json(RESULTS_DIR / "consistency.json", report)
    return report, dumps


def summarize():
    summary = {"schemes": {}, "rounds": ROUNDS}
    per_round = {s: [] for s in SCHEMES}
    for scheme in SCHEMES:
        for r in range(1, ROUNDS + 1):
            path = RAW_DIR / f"{scheme}-r{r}.json"
            per_round[scheme].append(read_json(path))

    baseline_mean = None
    baseline_qps = None
    for scheme in SCHEMES:
        rounds = per_round[scheme]
        means = [rd["latency"]["mean_ms"] for rd in rounds]
        sd = statistics_stdev(means)
        final_mean = sum(means) / len(means)
        qps = 1000.0 / final_mean
        stages = {}
        for rd in rounds:
            for k, v in rd.get("stage_ms", {}).items():
                if v is not None:
                    stages.setdefault(k, []).append(v)
        stages = {k: sum(v) / len(v) for k, v in stages.items()}
        entry = {
            "scheme": scheme,
            "engine": rounds[0]["engine"],
            "engine_sha256": rounds[0]["engine_sha256"],
            "round_means_ms": means,
            "mean_ms": final_mean,
            "sd_round_ms": sd,
            "min_round_ms": min(means),
            "max_round_ms": max(means),
            "qps": qps,
            "stage_ms": stages,
            "round_sd_ms": [rd["latency"]["sd_ms"] for rd in rounds],
            "round_qps": [rd["qps"] for rd in rounds],
            "iters": rounds[0]["iters"],
            "warmup": rounds[0]["warmup"],
            "environment": rounds[0]["environment"],
        }
        if scheme == "ultralytics":
            baseline_mean, baseline_qps = final_mean, qps
        summary["schemes"][scheme] = entry

    for scheme, entry in summary["schemes"].items():
        entry["delta_ms_pct"] = (entry["mean_ms"] - baseline_mean) / baseline_mean * 100.0
        entry["delta_qps_pct"] = (entry["qps"] - baseline_qps) / baseline_qps * 100.0
        entry["speedup_vs_baseline"] = baseline_mean / entry["mean_ms"]

    write_json(RESULTS_DIR / "summary.json", summary)

    lines = ["scheme,engine_sha256,round1_ms,round2_ms,round3_ms,round4_ms,round5_ms,"
             "mean_ms,sd_round_ms,min_round_ms,max_round_ms,qps,delta_vs_ultralytics_pct"]
    for scheme in SCHEMES:
        e = summary["schemes"][scheme]
        lines.append(",".join(str(x) for x in [
            scheme, e["engine_sha256"][:16],
            *[f"{m:.4f}" for m in e["round_means_ms"]],
            f"{e['mean_ms']:.4f}", f"{e['sd_round_ms']:.4f}",
            f"{e['min_round_ms']:.4f}", f"{e['max_round_ms']:.4f}",
            f"{e['qps']:.2f}", f"{e['delta_ms_pct']:.2f}",
        ]))
    (RESULTS_DIR / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["scheme,round,iters,mean_ms,sd_ms,min_ms,max_ms,p50_ms,p90_ms,p99_ms,qps,"
             "stage_pre_ms,stage_infer_ms,stage_post_ms"]
    for scheme in SCHEMES:
        for rd in per_round[scheme]:
            st = rd.get("stage_ms", {})
            lines.append(",".join(str(x) for x in [
                scheme, rd["round"], rd["iters"],
                f"{rd['latency']['mean_ms']:.4f}", f"{rd['latency']['sd_ms']:.4f}",
                f"{rd['latency']['min_ms']:.4f}", f"{rd['latency']['max_ms']:.4f}",
                f"{rd['latency']['p50_ms']:.4f}", f"{rd['latency']['p90_ms']:.4f}",
                f"{rd['latency']['p99_ms']:.4f}", f"{rd['qps']:.2f}",
                st.get("preprocess", ""), st.get("inference", ""), st.get("postprocess", ""),
            ]))
    (RESULTS_DIR / "rounds.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def statistics_stdev(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return var ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--skip-runs", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "logs").mkdir(parents=True, exist_ok=True)

    missing = [s for s in SCHEMES if not ENGINES[s].exists()]
    if missing:
        raise SystemExit(f"missing engines for {missing}; run export_models.py first")

    write_json(RESULTS_DIR / "environment.json", environment())

    if not args.skip_check:
        report, _ = check_consistency(args)
        print(json.dumps(report, indent=2))
        if not report.get("ok", False):
            print("consistency check failed; benchmark aborted", file=sys.stderr)
            return 1

    if not args.skip_runs:
        for r in range(1, ROUNDS + 1):
            order = SCHEMES[r % len(SCHEMES):] + SCHEMES[:r % len(SCHEMES)]
            for scheme in order:
                out = RAW_DIR / f"{scheme}-r{r}.json"
                if out.exists():
                    print(f"skip existing {out.name}")
                    continue
                proc = run_scheme(scheme, args, out, ["--round", str(r)])
                if proc.returncode != 0:
                    write_json(RESULTS_DIR / "failure.json", {
                        "scheme": scheme, "round": r,
                        "reason": "process exited non-zero; see console/log",
                    })
                    raise SystemExit(f"{scheme} round {r} failed")
            time.sleep(2)

    summary = summarize()
    for scheme in SCHEMES:
        e = summary["schemes"][scheme]
        print(f"{scheme:16s} mean={e['mean_ms']:.3f} ms  qps={e['qps']:.1f}  "
              f"sd={e['sd_round_ms']:.3f}  delta={e['delta_ms_pct']:+.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
