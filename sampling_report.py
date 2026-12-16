"""Validate the paired sampling logs and rebuild a Markdown or JSON report offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze import LIMIT, comparison, first_event, read
from sampling_plot import chart

METHODS = ("full", "uniform", "balanced")
SEEDS = {"a": (631, 632, 633), "b": (641, 642, 643)}


def extract(log, ref, method, goal):
    epochs = log["epochs"]
    if (
        log["method"] != method
        or log["steps"] != 96
        or len(epochs) != 12
        or any(log[key] != ref[key] for key in ("seed", "split", "order", "init"))
    ):
        raise ValueError("Broken pair or incomplete run")
    previous = 0.0
    for i, e in enumerate(epochs, 1):
        expected = 32768 if i <= 3 or method == "full" else 24576
        if (
            e["epoch"] != i
            or e["targets"] != expected
            or not math.isfinite(e["valid"]["bpb"])
            or not previous < e["elapsed_s"] <= log["elapsed_s"]
            or not 0 <= e["selection_s"] <= e["elapsed_s"] - previous
        ):
            raise ValueError("Invalid training trace")
        previous = e["elapsed_s"]
        if (
            i <= 3
            and abs(e["valid"]["bpb"] - ref["epochs"][i - 1]["valid"]["bpb"]) > 1e-5
        ):
            raise ValueError("Different warm-up")
    if not math.isfinite(log["test"]["bpb"]):
        raise ValueError("Invalid test score")
    event = first_event(log, goal)
    return dict(
        seconds=log["elapsed_s"],
        targets=sum(e["targets"] for e in epochs),
        selection_s=sum(e["selection_s"] for e in epochs),
        test_bpb=log["test"]["bpb"],
        delta=log["test"]["bpb"] - ref["test"]["bpb"],
        hit_s=event["elapsed_s"] if event else None,
        hit_epoch=event["epoch"] if event else None,
        hit_targets=sum(e["targets"] for e in epochs[: event["epoch"]])
        if event
        else None,
    )


def check_audit(record, ref):
    if (
        record["step"] != 25
        or any(record[k] != ref[k] for k in ("seed", "init", "split"))
        or len(record["warm"]) != 3
    ):
        raise ValueError("Wrong diagnostic state")
    for x, y in zip(record["warm"], ref["epochs"][:3], strict=True):
        if not abs(x["valid"]["bpb"] - y["valid"]["bpb"]) <= 1e-5:
            raise ValueError("Replay diverged")
    stats = {}
    for mode in METHODS[1:]:
        data = record["audit"][mode]
        values = data["errors"]
        if len(values) != 4 or not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Expected four finite omission errors")
        if not 0 <= data["mean_gradient_error"] <= 2e-5:
            raise ValueError("Average gradient failed the numerical check")
        stats[mode] = dict(
            rms=math.sqrt(mean(x * x for x in values)), bias=data["mean_gradient_error"]
        )
    return stats


def summarize(rows, mode):
    arms = [row["arms"][mode] for row in rows]
    hits = [a["hit_s"] for a in arms if a["hit_s"] is not None]
    return dict(
        total_s=median(a["seconds"] for a in arms),
        hit_s=median(hits) if len(hits) == len(arms) else None,
        hits=len(hits),
        test_bpb=mean(a["test_bpb"] for a in arms),
        delta=mean(a["delta"] for a in arms),
        selection_ms=1000 * median(a["selection_s"] for a in arms),
    )


def analyze(folder):
    meta = read(folder / "manifest.json")
    for name, expected in meta["sources"].items():
        if (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"Changed source {name}")
    if meta["candidates"] != {"balanced": 16, "uniform": 1}:
        raise ValueError("Unexpected partitions")
    rows = []
    splits = {}
    for split, seeds in SEEDS.items():
        for seed in seeds:
            order = meta["orders"][str(seed)]
            if sorted(order) != sorted(METHODS) or meta["splits"][str(seed)] != split:
                raise ValueError("Wrong treatment set")
            logs = {k: read(folder / "runs" / f"{seed}-{k}.json") for k in order}
            ref = logs["full"]
            if ref["seed"] != seed or ref["split"] != split:
                raise ValueError("Unexpected seed or split")
            goal = min(e["valid"]["bpb"] for e in ref["epochs"]) + LIMIT
            arms = {k: extract(logs[k], ref, k, goal) for k in METHODS}
            audit = check_audit(read(folder / "audit" / f"{seed}.json"), ref)
            rows.append(dict(seed=seed, split=split, goal=goal, arms=arms, audit=audit))
        group = [r for r in rows if r["split"] == split]
        splits[split] = {name: summarize(group, name) for name in METHODS}
    wins = {
        name: all(
            s[name]["hit_s"] is not None
            and s[name]["hit_s"] < s["full"]["hit_s"]
            and s[name]["delta"] <= LIMIT
            for s in splits.values()
        )
        for name in METHODS[1:]
    }
    pairs = {name: comparison(rows, name, "full") for name in METHODS[1:]}
    pairs["balanced_vs_uniform"] = comparison(rows, "balanced", "uniform")
    return dict(splits=splits, pairs=pairs, practical_win=wins, rows=rows)


def markdown(data):
    def time(t):
        return "—" if t is None else f"{t:.2f}"

    def cell(a):
        if a["hit_s"] is None:
            return "—"
        return f"{time(a['hit_s'])} s · {a['hit_epoch']} · {a['hit_targets']:,}"

    lines = [
        "# Does balancing byte frequencies help smaller batches?",
        "",
        "Six paired seeds, two known C/C++ splits and 18 runs. All methods use 32 windows for three epochs. Uniform and balanced sampling then train on 24 of 32 windows per step. All methods update every layer. See the [study plan](../selection.md) and [run metadata](manifest.json).",
        "",
        "![Time and training targets by split and seed relative to full training](cost.svg)",
        "",
        "## Time to the same validation quality",
        "",
        "A target is the best full validation score for that seed plus 0.03 bits per byte (BPB). Each cell gives seconds, epoch and total training targets processed at the first qualifying epoch. A dash means the run did not reach the threshold.",
        "",
        "| Split | Seed | Target BPB | Full | Uniform | Balanced |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in data["rows"]:
        cells = " | ".join(cell(row["arms"][k]) for k in METHODS)
        lines.append(
            f"| {row['split'].upper()} | {row['seed']} | {row['goal']:.4f} | {cells} |"
        )
    lines.extend(
        [
            "",
            "## End-to-end results",
            "",
            "Times are medians over three runs per split. Total time includes validation and row selection. Selection is the elapsed time spent choosing and gathering rows on the CPU within each run. Test scores are means from the final weights. The last column gives the change relative to full training, where a positive value indicates higher loss.",
            "",
            "| Split | Method | Hits | Time to target (s) | Total (s) | Selection (ms) | Test BPB | Change |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split, methods in data["splits"].items():
        for mode, s in methods.items():
            lines.append(
                f"| {split.upper()} | {mode.title()} | {s['hits']}/3 | {time(s['hit_s'])} | {time(s['total_s'])} | {s['selection_ms']:.1f} | {s['test_bpb']:.4f} | {s['delta']:+.4f} |"
            )
    lines.extend(
        [
            "",
            "Each full run processes 393,216 targets. Each smaller-batch run processes 319,488, a reduction of 18.75% across 96 updates. The number of targets needed to reach the threshold can differ from these totals.",
            "",
            "A practical speedup requires hitting every target, reducing median time to target on each split, and increasing average test loss by at most 0.03 BPB per split. A split with any miss has no median time to target.",
            "",
        ]
    )
    for mode in METHODS[1:]:
        p = data["pairs"][mode]
        status = "passed" if data["practical_win"][mode] else "missed"
        lines.append(
            f"- **{mode.title()}** reached {p['both_hit']} of 6 targets and beat full training on time to target in {p['wins_both_hit']} of 6 pairs. It {status} the speedup criterion."
        )
    d = data["pairs"]["balanced_vs_uniform"]
    lines.extend(
        [
            "",
            f"Both smaller-batch methods reached their targets in {d['both_hit']} pairs. Balanced sampling reached the target first in {d['wins_both_hit']} of those pairs. Balanced sampling had lower final test BPB in {d['lower_bpb']} of 6 pairs.",
            "",
            "## Gradient check outside the timing runs",
            "",
            "We replayed the three warm-up epochs for each seed and compared both partitions on the first batch of epoch 4 with the same model state. For each partition we enumerated all four groups that could be omitted. RMS is the root mean square of the four relative L2 errors against the full raw gradient. The final column shows the larger of the two relative errors after averaging each partition's four gradients.",
            "",
            "| Seed | Uniform RMS | Balanced RMS | Max error of the mean |",
            "|---:|---:|---:|---:|",
        ]
    )
    better = 0
    for row in data["rows"]:
        a = row["audit"]
        u, b = a["uniform"]["rms"], a["balanced"]["rms"]
        better += b < u
        bias = max(v["bias"] for v in a.values())
        lines.append(f"| {row['seed']} | {u:.6f} | {b:.6f} | {bias:.2e} |")
    lines.extend(
        [
            "",
            f"Balancing reduced RMS error on {better} of 6 diagnostic batches. The expectation check concerns raw gradients before clipping. It does not imply identical optimizer steps. The small sample and variable device speed limit conclusions about other workloads.",
            "",
            "## Rebuild this report",
            "",
            "From the repository root, run the following command using Python 3.10 or later. No GPU, training data or third-party packages are needed for analysis.",
            "",
            "```sh",
            "python3 sampling_report.py sampling > rebuilt.md",
            "python3 sampling_report.py sampling --svg > cost.svg",
            "```",
            "",
            "Use `--json` for the individual measurements and comparisons. The [training logs](runs/) and [gradient checks](audit/) are separate.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    output = p.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--svg", action="store_true")
    args = p.parse_args()
    stats = analyze(args.folder)
    if args.svg:
        print(chart(stats["rows"]))
    elif args.json:
        print(json.dumps(stats, indent=2, allow_nan=False))
    else:
        print(markdown(stats), end="")
