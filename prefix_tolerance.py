"""Exploratory tolerance requested after the fixed-depth protocol was frozen."""

import argparse
from pathlib import Path
from statistics import median

import prefix_protocol as p
from prefix_report import fmt, read_all

DROP = 0.02


def score_at_end(runs, k):
    return runs[k]["curve"][-1]


def best_endpoint(runs):
    # Break tied top accuracies by lower BPB, then lower elapsed time.
    return min(
        p.FIXED,
        key=lambda k: (
            -score_at_end(runs, k)["accuracy"],
            score_at_end(runs, k)["bpb"],
            runs[k]["total"],
        ),
    )


def eligible(runs, k, drop=DROP):
    high = score_at_end(runs, best_endpoint(runs))["accuracy"]
    return high - score_at_end(runs, k)["accuracy"] <= drop + 1e-12


def fastest_fixed(runs, drop=DROP):
    return min(
        (k for k in p.FIXED if eligible(runs, k, drop)), key=lambda k: runs[k]["total"]
    )


def observed(runs, k):
    return next(
        (
            v
            for v in runs[k]["curve"]
            if (k != p.GROW or v["depth"] == 12)
            and v["accuracy"] >= 0.67
            and v["bpb"] <= p.BPB
        ),
        None,
    )


def verified(runs, k):
    # Only the strict hit and final state actually went through reload.
    if runs[k]["hit"]:
        return runs[k]["hit"]["time"]
    last = score_at_end(runs, k)
    if (
        last["accuracy"] >= 0.67
        and last["bpb"] <= p.BPB
        and (k != p.GROW or last["depth"] == 12)
    ):
        return runs[k]["total"]
    return None


def first(runs, lookup):
    times = [(lookup(runs, k), k) for k in p.FIXED]
    return min((x for x in times if x[0] is not None), default=(None, None))


def observed_time(runs, k):
    point = observed(runs, k)
    return point["elapsed"] if point else None


def summary(trials):
    groups = [t["runs"] for t in trials.values()]
    all_feasible = []
    stats = {}
    for k in p.ARMS:
        passed = sum(eligible(r, k) for r in groups)
        deltas = [
            100
            * (
                score_at_end(r, best_endpoint(r))["accuracy"]
                - score_at_end(r, k)["accuracy"]
            )
            for r in groups
        ]
        stats[k] = dict(
            passed=passed,
            drop=max(deltas),
            seconds=median(r[k]["total"] for r in groups),
            bpb=median(score_at_end(r, k)["bpb"] for r in groups),
            accuracy=median(score_at_end(r, k)["accuracy"] for r in groups),
            vs12=median(r["12"]["total"] / r[k]["total"] for r in groups),
            joint=sum(bool(observed(r, k)) for r in groups),
        )
        if k in p.FIXED and passed == len(groups):
            all_feasible.append(k)
    pick = min(all_feasible, key=lambda k: stats[k]["seconds"], default=None)
    return stats, pick


def render(trials):
    stats, pick = summary(trials)
    n = len(trials)
    out = [
        "# Exploratory two-percentage-point accuracy allowance",
        "",
        "This analysis was requested after [the protocol](../../prefix_protocol.md) was frozen and after partial results were visible. It does not change the [primary outcome](README.md). Two percentage points refers to absolute next-byte accuracy on signal. This is separate from an allowable change in BPB. No new training or test-set access.",
        "",
        "## Verified end of pass with an accuracy allowance",
        "",
        "Within each paired seed, subtract two percentage points from the highest final accuracy of the five fixed prefixes. Use this same floor for growth and all fixed depths. There is no BPB filter here. Compare time through final save, reload and rescoring, including any earlier checkpoint overhead. A single fixed choice must satisfy the floor on every observed seed. Rank those choices by median verified pass time. This selection uses these seeds and needs independent replication.",
        "",
        "| Arm | Meets floor | Worst loss (pp) | Median s | Median BPB | Median accuracy | Median paired ratio vs 12 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in stats.items():
        out.append(
            f"| {k} | {s['passed']}/{n} | {s['drop']:.3f} | {s['seconds']:.3f} | {s['bpb']:.6f} | {100 * s['accuracy']:.3f}% | {s['vs12']:.3f}× |"
        )
    out += [
        "",
        f"Fastest qualifying single fixed prefix across these seeds is {pick} blocks."
        if pick
        else "No single fixed prefix qualified across all seeds.",
        "",
        "| Seed | Best accuracy arm | Floor | Fastest eligible fixed | Fixed s | Fixed BPB | Growth s | Growth BPB | Growth loss (pp) | Fixed / growth if eligible |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, t in trials.items():
        r = t["runs"]
        ref = best_endpoint(r)
        k = fastest_fixed(r)
        base = score_at_end(r, ref)["accuracy"]
        g = score_at_end(r, p.GROW)
        ratio = (
            f"{r[k]['total'] / r[p.GROW]['total']:.3f}×"
            if eligible(r, p.GROW)
            else "miss"
        )
        out.append(
            f"| {seed} | {ref} | {100 * (base - DROP):.3f}% | {k} | {r[k]['total']:.3f} | {score_at_end(r, k)['bpb']:.6f} | {r[p.GROW]['total']:.3f} | {g['bpb']:.6f} | {100 * (base - g['accuracy']):.3f} | {ratio} |"
        )
    out += [
        "",
        "The per-seed choice is retrospective and can vary by seed. The denominator for the last column is growth time. Values below one favor the fixed alternative. The ratios versus twelve in the first table can include arms that missed the floor.",
        "",
        "## Keep BPB ≤ 1.65 and reduce the accuracy threshold to 67%",
        "",
        "Time at the first qualifying observation includes any strict checkpoint already taken then. There was no mandatory export at the new threshold. The last two columns consider only actual strict-target and final checkpoints. They give the earliest known qualifying verified times in this archive, not hypothetical first-hit export times. A dash denotes no observed qualifying point or checkpoint. Growth must reach full depth first.",
        "",
        "| Seed | First fixed check (blocks) | Check s | Growth check s | First verified fixed (blocks) | Verified s | Growth verified s |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, t in trials.items():
        r = t["runs"]
        at, a = first(r, observed_time)
        vt, v = first(r, verified)
        out.append(
            f"| {seed} | {a or '—'} | {fmt(at)} | {fmt(observed_time(r, p.GROW))} | {v or '—'} | {fmt(vt)} | {fmt(verified(r, p.GROW))} |"
        )
    out += [
        "",
        "| Arm | Seeds with joint observation | Seeds with qualifying verified checkpoint |",
        "|---|---:|---:|",
    ]
    for k, s in stats.items():
        out.append(
            f"| {k} | {s['joint']}/{n} | {sum(verified(t['runs'], k) is not None for t in trials.values())}/{n} |"
        )
    out += [
        "",
        "These rules answer different questions. Neither establishes statistical equivalence within two points on a new corpus. [Source](../../prefix_tolerance.py)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(render(read_all(ap.parse_args().root)))
