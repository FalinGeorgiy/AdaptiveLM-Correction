"""Offline comparison of staged and full-width training at the same final size."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze import read
from count_report import score_check
from growth_design import ARMS, MAX_RATE, MIN_RATE, ORDERS, PROBE_RATE, TARGET_KL, split
from growth_plot import chart

PARTS = {"a": "Lua / fmt A", "b": "Lua / fmt B", "c": "zlib / GoogleTest"}
WIDE = dict(width=768, layers=16, split=10, context=128, batch=32, epochs=1, lr=2e-6)


def check_run(log, arm, seed, ref):
    growing = arm.startswith("grow")
    if (
        log["method"] != arm
        or log["seed"] != seed
        or log["split"] != split(seed)
        or log["parameters"] != 113849856
        or log["steps"] != 8
        or log["compact_steps"] != (7 if growing else 0)
        or len(log["epochs"]) != 1
        or log["epochs"][0]["epoch"] != 1
        or log["base_init"] != ref["base_init"]
        or log["epochs"][0]["order"] != ref["epochs"][0]["order"]
        or log["epochs"][0]["elapsed_s"] != log["elapsed_s"]
        or not math.isfinite(log["epochs"][0]["train_nll"])
        or not 0 <= log["reload_gap"] <= 1e-5
        or not 0 < log["build_s"] < log["elapsed_s"] < math.inf
        or not 0 <= log["switch_s"] < log["elapsed_s"] - log["build_s"]
        or (log["switch_s"] > 0) != growing
    ):
        raise ValueError(f"Unpaired or invalid run for {seed}-{arm}")
    if growing:
        if not (
            0 <= log["max_logit_gap"] <= 0.005
            and 0 < log["min_new_output_max"] < math.inf
        ):
            raise ValueError("Invalid expansion or inactive residual branch")
    elif log["max_logit_gap"] is not None or log["min_new_output_max"] is not None:
        raise ValueError("Unexpected expansion")
    expected = {"grow-auto": [1, 8], "wide-auto": [1]}.get(arm, [])
    if [t["step"] for t in log["calibration"]] != expected:
        raise ValueError("Unexpected calibration schedule")
    for t in log["calibration"]:
        kl = t["probe_kl"]
        rate = PROBE_RATE * math.sqrt(TARGET_KL / max(kl, 1e-12))
        if (
            not math.isfinite(kl)
            or kl < -1e-6
            or not math.isclose(
                t["peak"], max(MIN_RATE, min(rate, MAX_RATE)), rel_tol=1e-9
            )
        ):
            raise ValueError("Invalid calibration")
    score_check(log["epochs"][0]["valid"], 12288)
    score_check(log["test"], 16384)


def paired(ref, candidate):
    def final_bpb(r):
        if "curve" in r:
            return r["curve"][-1]["bpb"]
        return r["epochs"][-1]["valid"]["bpb"]

    ratio = ref["elapsed_s"] / candidate["elapsed_s"]
    checks = dict(
        time=ratio > 1,
        validation=final_bpb(candidate) <= final_bpb(ref),
        bpb=candidate["test"]["bpb"] <= ref["test"]["bpb"],
        accuracy=candidate["test"]["accuracy"] >= ref["test"]["accuracy"],
    )
    return {"ratio": ratio, "misses": [k for k, ok in checks.items() if not ok]}


def analyze(folder):
    meta = read(folder / "manifest.json")
    controls = read(folder / "controls.json")
    if (
        meta["orders"] != ORDERS
        or meta["configs"] != dict.fromkeys(ARMS, WIDE)
        or set(meta["datasets"]) != set(PARTS)
        or set(controls) != set(PARTS)
    ):
        raise ValueError("Unexpected experiment design")
    paths = {f"{s}-{a}.json" for s in ORDERS for a in ARMS}
    if {p.name for p in (folder / "runs").glob("*.json")} != paths:
        raise ValueError("Expected 24 runs")
    data = {}
    for part in PARTS:
        for control in ("compact", "table"):
            for stage, n in (("valid", 12288), ("test", 16384)):
                score_check(controls[part][control][stage], n)
        if controls[part]["compact"]["seed"] != 790:
            raise ValueError("Unexpected reference seed")
        trials = {}
        for seed in map(int, ORDERS):
            if split(seed) != part:
                continue
            logs = {a: read(folder / "runs" / f"{seed}-{a}.json") for a in ARMS}
            for a, x in logs.items():
                check_run(x, a, seed, logs["wide"])
                x["comparison"] = paired(logs["wide"], x)
            trials[seed] = logs
        summary = {}
        for arm in ARMS:
            samples = [r[arm] for r in trials.values()]
            summary[arm] = dict(
                seconds=median(x["elapsed_s"] for x in samples),
                switch=median(x["switch_s"] for x in samples),
                bpb=mean(x["test"]["bpb"] for x in samples),
                accuracy=mean(x["test"]["accuracy"] for x in samples),
                valid=mean(x["epochs"][0]["valid"]["bpb"] for x in samples),
                ratio=median(x["comparison"]["ratio"] for x in samples),
                wins=sum(not x["comparison"]["misses"] for x in samples),
                peak=max(x["peak_mlx_bytes"] for x in samples) / 2**30,
            )
        data[part] = dict(summary=summary, trials=trials, controls=controls[part])
    return dict(hardware=meta["hardware"], splits=data)


def markdown(result):
    data = result["splits"]
    lines = [
        f"# Progressive growth on {result['hardware']}",
        "",
        "The [study plan](../../growth_protocol.md) fixes the main comparison before testing C. All methods use eight AdamW updates and finish at 113,849,856 parameters. The grow methods take seven updates at 1,268,736 parameters, expand the learned weights and take one update at full width. See the [manifest](manifest.json), [24 logs](runs/), [quality controls](controls.json) and [implementation](../../growth_train.py).",
        "",
        "![Time to fit and both test metrics on each split](comparison.svg)",
        "",
        "## Time and quality",
        "",
        "Each split has two seeds in opposite treatment orders. Times are medians, scores are means and memory is the maximum MLX peak allocation. A ratio above one means the candidate was faster than wide. We calculate each ratio within a seed before taking the median. A strict win requires lower elapsed time, no higher validation or test bits per byte (BPB) and no lower test accuracy. All comparisons use unrounded scores.",
        "",
        "| Split | Mode | Seconds | Ratio | Wins | Valid BPB | Test BPB | Test accuracy | Peak GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, d in data.items():
        for arm, s in d["summary"].items():
            ratio, wins = (
                ("—", "—")
                if arm == "wide"
                else (f"{s['ratio']:.2f}×", f"{s['wins']}/2")
            )
            lines.append(
                f"| {key.upper()} | {arm} | {s['seconds']:.3f} | {ratio} | {wins} | {s['valid']:.4f} | {s['bpb']:.4f} | {s['accuracy']:.2%} | {s['peak']:.2f} |"
            )
    lines += [
        "",
        "## How much does width buy?",
        "",
        "These untimed references use the same test rows. Compact takes all eight steps on the smaller network with seed 790. Table looks up the smoothed training distribution directly. Neither returns a wide model.",
        "",
        "| Projects | Table BPB | Table accuracy | Compact BPB | Compact accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, d in data.items():
        table = d["controls"]["table"]["test"]
        compact = d["controls"]["compact"]["test"]
        lines.append(
            f"| {PARTS[key]} | {table['bpb']:.4f} | {table['accuracy']:.2%} | {compact['bpb']:.4f} | {compact['accuracy']:.2%} |"
        )
    lines += [
        "",
        "## Rate sensitivity",
        "",
        "Within each architecture schedule, subtract the fixed rate result from the automatic result. Negative BPB and positive accuracy changes favor calibration. Times include the training probes.",
        "",
        "| Split | Schedule | Time change (s) | Test BPB change | Accuracy change (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for key, d in data.items():
        for arm in ("wide", "grow"):
            base, auto = d["summary"][arm], d["summary"][arm + "-auto"]
            lines.append(
                f"| {key.upper()} | {arm} | {auto['seconds'] - base['seconds']:+.3f} | {auto['bpb'] - base['bpb']:+.5f} | {100 * (auto['accuracy'] - base['accuracy']):+.3f} |"
            )
    lines += [
        "",
        "## Individual pairs",
        "",
        "Rates are peak values in stage order, before global cosine decay. The switch time and maximum absolute logit difference include a check on two training sequences. Every new block must have a nonzero feed-forward output matrix after the final step. Every saved model is reloaded and scored before logging.",
        "",
        "| Seed | Method | Time (s) | Switch (s) | Logit gap | Peak rates | Valid BPB | Test BPB | Accuracy | Ratio | Missed checks |",
        "|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for d in data.values():
        for seed, logs in d["trials"].items():
            for arm, x in logs.items():
                rates = (
                    " / ".join(f"{r['peak']:.3g}" for r in x["calibration"]) or "2e-6"
                )
                gap = (
                    f"{x['max_logit_gap']:.2e}"
                    if x["max_logit_gap"] is not None
                    else "—"
                )
                check = x["comparison"]
                missed = ", ".join(check["misses"]) or "None"
                ratio, missed = (
                    ("—", "Reference")
                    if arm == "wide"
                    else (f"{check['ratio']:.2f}×", missed)
                )
                lines.append(
                    f"| {seed} | {arm} | {x['elapsed_s']:.3f} | {x['switch_s']:.3f} | {gap} | {rates} | {x['epochs'][0]['valid']['bpb']:.4f} | {x['test']['bpb']:.4f} | {x['test']['accuracy']:.2%} | {ratio} | {missed} |"
                )
    lines += [
        "",
        "A and B were used during development. C fits separate training files from two new projects. The timing excludes shared corpus preparation, test evaluation and checkpoint I/O. It includes weight construction, the switch, rate probes and validation. Two seeds on short runs cannot establish convergence or large-scale cost savings.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    output = p.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--svg", action="store_true")
    args = p.parse_args()
    result = analyze(args.folder)
    if args.svg:
        print(chart(result))
    elif args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(markdown(result))
