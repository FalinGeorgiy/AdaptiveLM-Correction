"""Rebuild a paired, fixed-budget initialization by optimizer comparison."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze import read
from count_report import score_check
from optimizer_design import ARMS, ORDERS, PEAK, split
from optimizer_plot import chart

NAMES = {
    "random-adamw": "Random + AdamW",
    "adaptive-adamw": "AdaptiveLM + AdamW",
    "random-muon": "Random + Muon",
    "adaptive-muon": "AdaptiveLM + Muon",
}
PAIRS = [
    ("random-adamw", "adaptive-adamw", "Adaptive start with AdamW"),
    ("random-muon", "adaptive-muon", "Adaptive start with Muon"),
    ("random-adamw", "random-muon", "Muon with random start"),
    ("adaptive-adamw", "adaptive-muon", "Muon with adaptive start"),
]


def check_pairing(logs, seed):
    ref = logs["random-adamw"]
    for arm, run in logs.items():
        adaptive = arm.startswith("adaptive-")
        if (
            run["method"] != arm
            or run["seed"] != seed
            or run["split"] != split(seed)
            or run["parameters"] != 113849856
            or run["steps"] != 8
            or len(run["epochs"]) != 1
            or run["epochs"][0]["epoch"] != 1
            or run["base_init"] != ref["base_init"]
            or run["start"] != logs[arm.split("-")[0] + "-adamw"]["start"]
            or (run["start"] != run["base_init"]) != adaptive
            or run["epochs"][0]["order"] != ref["epochs"][0]["order"]
            or not 0 <= run["reload_gap"] <= 1e-5
            or not 0
            <= run["build_s"]
            < run["epochs"][0]["elapsed_s"]
            <= run["elapsed_s"]
            < math.inf
            or (run["build_s"] > 0) != adaptive
            or run["start"] == run["final"]
        ):
            raise ValueError(f"Unpaired or invalid run for {seed}-{arm}")
        score_check(run["epochs"][0]["valid"], 12288)
        score_check(run["test"], 16384)


def analyze(folder):
    meta = read(folder / "manifest.json")
    if meta["orders"] != ORDERS or set(meta["configs"]) != set(ARMS):
        raise ValueError("Unexpected trial design")
    for cfg in meta["configs"].values():
        if cfg != dict(
            width=768, layers=16, split=10, batch=32, context=128, lr=PEAK, epochs=1
        ):
            raise ValueError("Unexpected architecture or learning rate")
    if {p.name for p in (folder / "runs").glob("*.json")} != {
        f"{s}-{a}.json" for s in ORDERS for a in ARMS
    }:
        raise ValueError("Expected 16 runs")
    data = {}
    for part in ("a", "b"):
        trials = {}
        for seed in map(int, ORDERS):
            if split(seed) != part:
                continue
            logs = {arm: read(folder / "runs" / f"{seed}-{arm}.json") for arm in ARMS}
            check_pairing(logs, seed)
            trials[seed] = logs
        summary = {}
        for arm in ARMS:
            samples = [r[arm] for r in trials.values()]
            summary[arm] = dict(
                seconds=median(x["elapsed_s"] for x in samples),
                bpb=mean(x["test"]["bpb"] for x in samples),
                accuracy=mean(x["test"]["accuracy"] for x in samples),
                valid=mean(x["epochs"][0]["valid"]["bpb"] for x in samples),
                peak=max(x["peak_mlx_bytes"] for x in samples) / 2**30,
            )
        effects = []
        for a, b, name in PAIRS:
            effects.append(
                dict(
                    name=name,
                    bpb=summary[b]["bpb"] - summary[a]["bpb"],
                    pp=100 * (summary[b]["accuracy"] - summary[a]["accuracy"]),
                    time=median(
                        logs[b]["elapsed_s"] / logs[a]["elapsed_s"]
                        for logs in trials.values()
                    ),
                )
            )
        data[part] = dict(summary=summary, effects=effects, trials=trials)
    return data


def markdown(data):
    lines = [
        "# AdamW and Muon at a fixed budget",
        "",
        "All 16 runs use the same 113,849,856-parameter Transformer on a Tesla T4. Each sees 32,768 training targets in eight updates. Each seed has identical starting weights across optimizers within each initialization and identical data order across all four methods. See the [protocol](../../optimizer_protocol.md), [manifest](manifest.json) and [raw logs](runs/).",
        "",
        "Muon updates 96 hidden matrices. AdamW updates the embeddings, readout, biases and normalization parameters in the hybrid. The adaptive start uses the three-byte initializer. Both starts share a learning rate schedule within each optimizer. The adaptive AdamW peak is 150 times the value in the [wide pilot](../wide/README.md).",
        "",
        "![Time and test quality across the four configurations](comparison.svg)",
        "",
        "## Results",
        "",
        "Each row summarizes two seeds. Time includes initialization, starting weight hashes, optimization and validation. We report median time, mean quality and maximum MLX peak allocation. Lower bits per byte (BPB) and higher next-byte accuracy are better.",
        "",
        "| Split | Configuration | Seconds | Valid BPB | Test BPB | Test accuracy | Peak GiB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for part, item in data.items():
        for arm, s in item["summary"].items():
            lines.append(
                f"| {part.upper()} | {NAMES[arm]} | {s['seconds']:.2f} | {s['valid']:.4f} | {s['bpb']:.4f} | {s['accuracy']:.2%} | {s['peak']:.2f} |"
            )
    lines += [
        "",
        "## Change one factor",
        "",
        "Differences compare the named change to its counterpart. Negative BPB and positive accuracy changes favor the named change. A paired time ratio below one means it finished sooner. These are fixed-budget comparisons. They do not measure convergence time.",
        "",
        "| Split | Change | Test BPB change | Accuracy change (pp) | Time ratio |",
        "|---|---|---:|---:|---:|",
    ]
    for part, item in data.items():
        for e in item["effects"]:
            lines.append(
                f"| {part.upper()} | {e['name']} | {e['bpb']:+.4f} | {e['pp']:+.2f} | {e['time']:.3f}× |"
            )
    lines += [
        "",
        "## Per-seed scores",
        "",
        "| Seed | Configuration | Seconds | Test BPB | Test accuracy |",
        "|---:|---|---:|---:|---:|",
    ]
    for item in data.values():
        for seed, logs in item["trials"].items():
            for arm, x in logs.items():
                lines.append(
                    f"| {seed} | {NAMES[arm]} | {x['elapsed_s']:.3f} | {x['test']['bpb']:.4f} | {x['test']['accuracy']:.2%} |"
                )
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
        print(chart(result, NAMES))
    elif args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(markdown(result))
