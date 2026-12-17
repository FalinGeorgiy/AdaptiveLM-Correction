"""Common-support comparisons of matched, untuned fixed-depth prefixes."""

import argparse
import csv
import sys
from pathlib import Path

import small_plan as p
from research import forward, params
from small_report import audit
from stream_report import require


def step_flops(depth):
    # Rough dense training work only, no backward pass for the validation batches.
    return 3 * forward(p.WIDTH, depth) * p.BATCH * 128


def load(root):
    results = {}
    identity = set()
    env = []
    for stem, arms in [("run", p.ARMS), ("middle", p.MIDDLE)]:
        cfg, _, records = audit((root / f"{stem}.log").read_text(), arms)
        env.append(cfg)
        for name, run in zip(arms, records, strict=True):
            depth = p.DEPTHS[name]
            identity.add(run["initial"])
            for row in run["curve"]:
                row["flops"] = step_flops(depth) * row["step"]
            results[depth] = run
    require(
        len(identity) == 1 and env[0] == env[1],
        "Mismatched initializations or environments",
    )
    return dict(sorted(results.items()))


def common(results, axis):
    curves = {d: run["curve"] for d, run in results.items()}
    lower = max(c[0][axis] for c in curves.values())
    upper = min(c[-1][axis] for c in curves.values())
    grid = sorted(
        {r[axis] for c in curves.values() for r in c if lower <= r[axis] <= upper}
    )
    require(grid, "No common support")
    for limit in grid:
        choices = {
            d: next(r for r in reversed(c) if r[axis] <= limit)
            for d, c in curves.items()
        }
        best = min(
            choices, key=lambda d: (choices[d]["bpb"], -choices[d]["accuracy"], d)
        )
        yield limit, best, choices


def write_csv(results):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "axis",
            "budget",
            "depth",
            "best_bpb_depth",
            "step",
            "elapsed_s",
            "training_flops_estimate",
            "bpb",
            "accuracy",
        ]
    )
    for axis in ("step", "elapsed", "flops"):
        for limit, best, choices in common(results, axis):
            for d, r in choices.items():
                writer.writerow(
                    [
                        axis,
                        limit,
                        d,
                        best,
                        r["step"],
                        r["elapsed"],
                        r["flops"],
                        r["bpb"],
                        r["accuracy"],
                    ]
                )


def report(results):
    out = [
        "# Four fixed depths, one development seed",
        "",
        "Shared initialization, 1,399,104 resident parameters. Jobs ran four then twelve, and eight then six. The models share one recipe. The second pair was added after the initial screen began.",
        "",
        "| Blocks | Active parameters | Final BPB | Final accuracy | Verified pass (s) | First joint step | Verified target (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    hits = []
    for d, run in results.items():
        end = run["curve"][-1]
        hit = run["hit"]
        attained = "miss | —"
        if hit:
            hits.append((hit["ready"], d))
            attained = f"{hit['step']:,} | {hit['ready']:.3f}"
        out.append(
            f"| {d} | {params(p.WIDTH, d):,} | {end['bpb']:.6f} | {100 * end['accuracy']:.3f}% | {run['end']['total']:.3f} | {attained} |"
        )
    if hits:
        elapsed, d = min(hits)
        out.extend(
            [
                "",
                f"The fastest observed verified checkpoint satisfying both thresholds came from {d} blocks at {elapsed:.3f} seconds.",
            ]
        )
    out.extend(
        [
            "",
            "![Four depth curves](depths.svg)",
            "",
            "## End of common support",
            "",
            "| Budget | Best BPB depth | BPB | Accuracy | Latest completed step |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for axis in ("step", "elapsed", "flops"):
        limit, best, choices = list(common(results, axis))[-1]
        desc = {
            "step": f"{limit:,} updates",
            "elapsed": f"{limit:.3f} seconds",
            "flops": f"{limit / 1e12:.3f} estimated training TFLOP",
        }[axis]
        r = choices[best]
        out.append(
            f"| {desc} | {best} | {r['bpb']:.6f} | {100 * r['accuracy']:.3f}% | {r['step']:,} |"
        )
    out.extend(
        [
            "",
            "[Every common budget and all candidates](frontier.csv) · [First pair](README.md) · [Additional controls](middle.log) · [Protocol](../../small_middle.md)",
            "",
            "Budgets use the union of observed checks inside the shared range. Take the last available measurement at each limit, then the lowest BPB, with higher accuracy and smaller depth breaking ties. This descriptive envelope cannot serve as a switching policy. Each score is from an independent trajectory.",
            "",
            "FLOPs approximate training only as three times the forward matrix products including dense attention and output head. Timers include routine checks. Target times additionally include saving, loading and rescoring. Separate allocations confound timing, and tuning and independent test evaluation remain outstanding.",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    runs = load(args.root)
    if args.csv:
        write_csv(runs)
    else:
        print(report(runs))
