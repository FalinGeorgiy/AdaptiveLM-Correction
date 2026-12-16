"""Recompute the strict count-initialization comparison from published logs."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze import first_event, read
from count_plot import chart

SPLITS = {"a": [671, 672, 673, 674], "b": [681, 682, 683, 684]}


def score_check(score, n):
    if (
        score["tokens"] != n
        or not 0 <= score["accuracy"] <= 1
        or not 0 < score["bpb"] < math.inf
    ):
        raise ValueError("Invalid next-byte scores")


def pair(full, count, seed, split):
    for log, method, n in [(full, "full", 12), (count, "count", 4)]:
        if (
            log["seed"] != seed
            or log["split"] != split
            or log["method"] != method
            or log["steps"] != 8 * n
            or len(log["epochs"]) != n
            or log["parameters"] != 1268736
            or not 0 <= log["reload_gap"] <= 1e-5
            or not 0 <= log["build_s"] < log["elapsed_s"] < math.inf
        ):
            raise ValueError("Invalid run metadata")
        previous = log["build_s"]
        for i, event in enumerate(log["epochs"], 1):
            if (
                event["epoch"] != i
                or not previous < event["elapsed_s"] <= log["elapsed_s"]
            ):
                raise ValueError("Invalid epoch or timing")
            previous = event["elapsed_s"]
            score_check(event["valid"], 12288)
        score_check(log["test"], 16384)
    if full["base_init"] != count["base_init"] or any(
        f["order"] != c["order"]
        for f, c in zip(full["epochs"][:4], count["epochs"], strict=True)
    ):
        raise ValueError("Pair has different starting weights or data order")
    best = min(e["valid"]["bpb"] for e in full["epochs"])
    target = first_event(full, best + 0.03)
    final = count["epochs"][-1]["valid"]["bpb"]
    ratio = target["elapsed_s"] / count["elapsed_s"]
    checks = dict(
        time=ratio > 1,
        validation=final <= best,
        test_bpb=count["test"]["bpb"] <= full["test"]["bpb"],
        test_accuracy=count["test"]["accuracy"] >= full["test"]["accuracy"],
    )
    return dict(
        seed=seed,
        split=split,
        full_seconds=full["elapsed_s"],
        hit_epoch=target["epoch"],
        hit_seconds=target["elapsed_s"],
        count_seconds=count["elapsed_s"],
        build_seconds=count["build_s"],
        ratio=ratio,
        full_best=best,
        count_final=final,
        full_test=full["test"]["bpb"],
        count_test=count["test"]["bpb"],
        full_acc=full["test"]["accuracy"],
        count_acc=count["test"]["accuracy"],
        checks=checks,
        passed=all(checks.values()),
    )


def analyze(folder):
    meta = read(folder / "manifest.json")
    controls = read(folder / "controls.json")
    if set(meta["orders"]) != {str(s) for seeds in SPLITS.values() for s in seeds}:
        raise ValueError("Incomplete paired design")
    stats = {}
    for key, seeds in SPLITS.items():
        rows = []
        for seed in seeds:
            first = (seed % 10 in (1, 4)) == (key == "a")
            expected = ["full", "count"] if first else ["count", "full"]
            if meta["orders"][str(seed)] != expected:
                raise ValueError("Unexpected treatment order")
            full, count = [
                read(folder / "runs" / f"{seed}-{arm}.json")
                for arm in ("full", "count")
            ]
            rows.append(pair(full, count, seed, key))
        for name, n in (("valid", 12288), ("test", 16384)):
            for mode in ("table", "initial"):
                score_check(controls[key][name][mode], n)
        summary = {
            k: mean(r[k] for r in rows)
            for k in ("full_test", "count_test", "full_acc", "count_acc")
        }
        for k in (
            "full_seconds",
            "hit_seconds",
            "count_seconds",
            "ratio",
            "build_seconds",
        ):
            summary[k] = median(r[k] for r in rows)
        summary.update(
            passed=all(r["passed"] for r in rows),
            wins=sum(r["passed"] for r in rows),
            controls=controls[key],
            rows=rows,
        )
        stats[key] = summary
    repeat = folder / "repeat"
    if repeat.exists():
        other = read(repeat / "manifest.json")
        if any(
            other[k] != meta[k]
            for k in ("configs", "datasets", "hardware", "device", "mlx")
        ):
            raise ValueError("Incompatible repeat")
        for key, seeds in SPLITS.items():
            seed = seeds[-1]
            if other["orders"][str(seed)] != meta["orders"][str(seed)][::-1]:
                raise ValueError("Repeat should reverse treatment order")
            full, count = [
                read(repeat / "runs" / f"{seed}-{arm}.json")
                for arm in ("full", "count")
            ]
            for run in (full, count):
                original = read(folder / "runs" / f"{seed}-{run['method']}.json")
                if (
                    run["base_init"] != original["base_init"]
                    or run["epochs"][-1]["order"] != original["epochs"][-1]["order"]
                ):
                    raise ValueError("Repeat changed the seed or training sequence")
            stats[key]["repeat"] = pair(full, count, seed, key)
    return stats


def markdown(data):
    lines = [
        "# Count initialization on C and C++ source code",
        "",
        "Eight paired seeds on an Apple M1, four per split. All 16 runs use the same six-block, 1,268,736-parameter Transformer. See the [study plan](../count_protocol.md), [environment and input hashes](manifest.json), [individual logs](runs/) and [statistical controls](controls.json).",
        "",
        "![Training time and test loss for both splits](comparison.svg)",
        "",
        "## Time and held-out quality",
        "",
        "For each seed we charge the new method all four epochs, including the statistics pass and weight construction. For the random baseline we use its first epoch within 0.03 bits per byte (BPB) of its own best validation loss. The ratio is baseline time to target divided by total candidate time. Values above 1 favor count initialization.",
        "",
        "| Split | Strict wins | Median paired ratio | Baseline to target | Count total | Of which initialization | Baseline total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in data.items():
        lines.append(
            f"| {k.upper()} | {s['wins']}/4 | {s['ratio']:.2f}× | {s['hit_seconds']:.2f} s | {s['count_seconds']:.2f} s | {1000 * s['build_seconds']:.0f} ms | {s['full_seconds']:.2f} s |"
        )
    lines += [
        "",
        "Times are medians. Ratios are computed within pairs before taking the median. A strict win requires a lower time, final validation BPB at or below the best baseline BPB, and no regression in either final test BPB or accuracy. The 0.03 allowance only gives the baseline an earlier stop. All quality checks use zero tolerance.",
        "",
        "## What did the gradient updates add?",
        "",
        "The table uses smoothed training counts directly. The initial network encodes those probabilities approximately, before any optimizer updates. The final two rows per split are averages over four trained checkpoints. Lower BPB and higher next-byte accuracy are better.",
        "",
        "| Split | Predictor | Test BPB | Test accuracy |",
        "|---|---|---:|---:|",
    ]
    for k, s in data.items():
        for key, label in (
            ("table", "Count table only"),
            ("initial", "Initialized network, 0 updates"),
        ):
            t = s["controls"]["test"][key]
            lines.append(
                f"| {k.upper()} | {label} | {t['bpb']:.4f} | {t['accuracy']:.2%} |"
            )
        for key, label in (
            ("full", "Random start, 96 updates"),
            ("count", "Count start, 32 updates"),
        ):
            lines.append(
                f"| {k.upper()} | {label} | {s[key + '_test']:.4f} | {s[key + '_acc']:.2%} |"
            )
    lines += [
        "",
        "## Individual pairs",
        "",
        "Each quality cell lists the full baseline first and count initialization second. The baseline uses its best validation score and its final test score. The count method uses the final checkpoint for both.",
        "",
        "| Seed | Baseline to target | Count total | Ratio | Validation BPB | Test BPB | Test accuracy | Result |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in data.values():
        for r in s["rows"]:
            status = (
                "Pass"
                if r["passed"]
                else "Failed " + ", ".join(k for k, v in r["checks"].items() if not v)
            )
            lines.append(
                f"| {r['seed']} | {r['hit_seconds']:.2f} s (epoch {r['hit_epoch']}) | {r['count_seconds']:.2f} s | {r['ratio']:.2f}× | {r['full_best']:.4f} / {r['count_final']:.4f} | {r['full_test']:.4f} / {r['count_test']:.4f} | {r['full_acc']:.2%} / {r['count_acc']:.2%} | {status} |"
            )
    if all("repeat" in s for s in data.values()):
        lines += [
            "",
            "## Separate timing check",
            "",
            "After the main experiment, we repeated the last seed from each split in reverse treatment order without simultaneous local CPU tests. These are repeat measurements of the same examples and seeds. They do not enter the main medians. See the [repeat logs](repeat/runs/).",
            "",
            "| Seed | Baseline to target | Count total | Ratio | Test BPB (full / count) | Strict win |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for s in data.values():
            r = s["repeat"]
            lines.append(
                f"| {r['seed']} | {r['hit_seconds']:.2f} s | {r['count_seconds']:.2f} s | {r['ratio']:.2f}× | {r['full_test']:.4f} / {r['count_test']:.4f} | {'Yes' if r['passed'] else 'No'} |"
            )
    lines += [
        "",
        "## Scope",
        "",
        "These are end-to-end training recipe comparisons. The candidate uses a lower peak learning rate and 32 updates instead of 96. We do not infer a per-step speedup. The same two small splits were used during development. Seeds vary initialization and order, not the projects or training files. Timing depends on device load. Raw logs include all runs, and the checkpoint check reloads every model before comparing test scores.",
        "",
        "Rebuild from the repository root with `python3 count_report.py counts`. Add `--json` for machine-readable output or `--svg` to regenerate the chart.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    output = p.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--svg", action="store_true")
    args = p.parse_args()
    data = analyze(args.folder)
    if args.svg:
        print(chart(data))
    elif args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print(markdown(data), end="")
