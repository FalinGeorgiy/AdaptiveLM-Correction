"""Audit the new-project pair and separate training, writing and reload costs."""

import argparse
import json
import math
from pathlib import Path

from stream_report import SHORT, N, first, require, valid_score

ARMS = ("grow", "full")
SEED = 927181
TOTAL = 4096
SWITCH = 3072


def check(r, arm):
    n = SWITCH if arm == "grow" else 0
    require(r["arm"] == arm and r["seed"] == SEED, "Wrong arm or seed")
    require(
        (r["steps"], r["parameters"], r["short_steps"]) == (TOTAL, N, n),
        "Incorrect schedule",
    )
    require(
        r["optimizer_steps"] == [TOTAL - n, TOTAL]
        and len(r["train_nll"]) == TOTAL
        and all(0 <= v < math.inf for v in r["train_nll"]),
        "Incomplete training",
    )
    require(
        r["initial_gap"] == 0 and r["transfer_gap"] == (0 if n else None),
        "Broken identity",
    )
    require(
        r["checkpoint_bytes"] >= 4 * N and len(r["final"]) == 64,
        "Incomplete checkpoint",
    )
    require(
        0 < r["elapsed_s"] <= r["through_save_s"] < r["through_reload_s"] < math.inf,
        "Invalid timer",
    )
    require(valid_score(r["test"], 131072), "Invalid test")
    curve = r["curve"]
    require(
        [e["step"] for e in curve] == list(range(0, TOTAL + 1, 128)), "Invalid grid"
    )
    last = 0
    for e in curve:
        require(
            valid_score(e, 65536) and last < e["elapsed_s"] <= r["elapsed_s"],
            "Broken trajectory",
        )
        last = e["elapsed_s"]
    restored = r["reloaded_validation"]
    require(
        valid_score(restored, 65536)
        and all(curve[-1][k] == restored[k] for k in ("bpb", "accuracy", "tokens")),
        "Restored checkpoint mismatch",
    )


def load(root):
    meta = json.loads((root / "manifest.json").read_bytes())
    require(
        meta["public"]
        and tuple(meta["order"]) == ARMS
        and meta["seed"] == SEED
        and meta["windows"] == dict(train=32768, valid=512, test=1024),
        "Unexpected dataset or schedule",
    )
    names = {f"{SEED}-{k}.json" for k in ARMS}
    require(
        {x.name for x in (root / "runs").glob("*.json")} == names,
        "Missing or extra trial",
    )
    logs = {}
    for arm in ARMS:
        r = json.loads((root / "runs" / f"{SEED}-{arm}.json").read_bytes())
        check(r, arm)
        logs[arm] = r
    a, b = logs["full"], logs["grow"]
    require(
        all(a[k] == b[k] and len(a[k]) == 64 for k in ("order", "initial"))
        and all(a["curve"][0][k] == b["curve"][0][k] for k in ("bpb", "accuracy")),
        "Mismatched initialization or data",
    )
    return meta, a, b


def passed(a, b):
    return (
        b["through_reload_s"] < a["through_reload_s"]
        and b["curve"][-1]["bpb"] <= a["curve"][-1]["bpb"]
        and b["test"]["bpb"] <= a["test"]["bpb"]
        and b["test"]["accuracy"] >= a["test"]["accuracy"]
    )


def render(meta, a, b):
    print("# A second corpus and 4,096 updates with reload verification\n")
    ratio = a["through_reload_s"] / b["through_reload_s"]
    print(
        f"**The single-pair rule {'passed' if passed(a, b) else 'failed'}.** Time through reload and validation changed by a factor of {ratio:.3f}× (full divided by growth). Test BPB changed by {b['test']['bpb'] - a['test']['bpb']:+.5f}, and test accuracy by {100 * (b['test']['accuracy'] - a['test']['accuracy']):+.3f} percentage points. The rule requires less time, no higher validation or test BPB and no lower test accuracy.\n"
    )
    print(
        "Both schedules used seed 927181, the same full initial state and batch order. Growth ran first. This comparison uses fresh projects, a longer schedule and a different timer. One ordered pair provides no seed interval. It is separate from the [four paired trials](../stream/README.md).\n"
    )
    print("## What changed\n")
    print(
        "- One pass over 32,768 unique 129-byte windows from curl and Abseil, totaling 4,194,304 training targets. Each language supplies half the windows. The validation and test sets cover 65,536 and 131,072 targets in separate files. Exact matches with the smaller study are excluded."
    )
    print(
        "- Both models have 113,849,856 parameters. The first 3,072 growth steps use four active blocks, then all 16 train for 1,024 steps. Full depth trains all blocks from step one. AdamW settings match with a 128-step warmup and a cosine tail over the longer schedule."
    )
    print(
        f"- Both ran on {meta['hardware']} in Google Colab, PyTorch {meta['torch']}, CUDA {meta['cuda']}, Python {meta['python']} and NumPy {meta['numpy']}. Power settings and competing load were unobserved.\n"
    )
    print("## Costs and quality\n")
    print(
        "| Schedule | Fit s | Through write s | Through reload s | Peak allocated GiB | Validation BPB | Validation acc. | Test BPB | Test acc. |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in (a, b):
        e = r["curve"][-1]
        print(
            f"| {r['arm']} | {r['elapsed_s']:.2f} | {r['through_save_s']:.2f} | {r['through_reload_s']:.2f} | {r['peak_bytes'] / 2**30:.2f} | {e['bpb']:.5f} | {e['accuracy']:.3%} | {r['test']['bpb']:.5f} | {r['test']['accuracy']:.3%} |"
        )
    print(
        f"\nFit-only ratio {a['elapsed_s'] / b['elapsed_s']:.3f}×. The complete timer saved {a['through_reload_s'] - b['through_reload_s']:.2f} seconds ({1 - 1 / ratio:.1%}) on this run. The fit includes data transfer, model construction, initial fingerprint, training and 33 full validation passes. The complete timer adds fit preparation, final checks, saving the state dict, restoring into another model in the same process, checking its hash and repeating validation. Common downloads, sampling, warm-up, test scoring and metric export are excluded. Disk caching can affect the timings. Neither checkpoint includes optimizer state.\n"
    )
    print(
        "| Schedule | First step ≤ 2.50 BPB | Seconds to target | Best BPB (step) | Retries | Checkpoint bytes | Estimated TFLOP |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in (a, b):
        n = r["short_steps"]
        work = 6 * 1024 * (n * SHORT + (TOTAL - n) * N) / 1e12
        h = first(r)
        best = min(r["curve"], key=lambda e: e["bpb"])
        print(
            f"| {r['arm']} | {h['step'] if h else 'miss'} | {round(h['elapsed_s'], 2) if h else '—'} | {best['bpb']:.5f} ({best['step']}) | {r['overflows']} | {r['checkpoint_bytes']:,} | {work:.2f} |"
        )
    print(
        "\nAll validation scores use the full forward pass at a resolution of 128 updates. Training work is a 6ND proxy for active parameters. It excludes validation, attention score products, retries and optimizer cost. A single fixed-length comparison cannot establish time to convergence.\n"
    )
    print(
        "[Protocol](../../depth_protocol.md) · [Measured logs](runs/) · [Environment](manifest.json) · [Run instructions](../../BENCHMARKS.md)"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(*load(p.parse_args().root))
