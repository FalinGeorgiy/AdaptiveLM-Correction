"""Audit the fixed-depth challenge and compute causal clock comparisons."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

import prefix_protocol as p
from replay_report import check_job
from research import interval
from small_report import digest
from stream_report import require

SIGNAL = "35403f0b085536b45752a0e691b6a40d82cd873acefebdb2f81ce5d247695de8"


def parse_arm(rows, arm):
    tag, name, initial = next(rows)
    require(tag == "start" and name == arm and digest(initial), "Bad start")
    curve = []
    hit = None
    last = 0.0
    for i in range(p.INTERVAL, p.STEPS + 1, p.INTERVAL):
        row = next(rows)
        require(
            row[:4] == ["point", arm, i, p.depth(arm, i)],
            "Missing check or wrong depth",
        )
        loss, acc, elapsed, ready = row[4:]
        require(
            0 <= loss < math.inf and 0 <= acc <= 1 and last < elapsed < math.inf,
            "Invalid metric",
        )
        if hit is None and p.meets(arm, i, loss, acc):
            require(
                ready and last < ready[0] <= elapsed and digest(ready[1]),
                "Missing checkpoint",
            )
            hit = dict(time=ready[0], step=i, sha=ready[1])
        else:
            require(ready is None, "Unexpected hit")
        curve.append(
            dict(step=i, depth=row[3], bpb=loss, accuracy=acc, elapsed=elapsed)
        )
        last = elapsed
    tag, name, boundary, final, total, captures, peak = next(rows)
    require(
        tag == "end"
        and name == arm
        and last < total < math.inf
        and captures == 1 + int(arm == p.GROW)
        and peak > 0,
        "Invalid summary",
    )
    require(
        digest(boundary) and digest(final) and len({initial, boundary, final}) == 3,
        "Invalid weights",
    )
    if hit and hit["step"] == p.STEPS:
        require(hit["sha"] == final, "Final checkpoint changed")
    return dict(
        initial=initial,
        boundary=boundary,
        final=final,
        total=total,
        peak=peak,
        curve=curve,
        hit=hit,
    )


def read_seed(root, seed):
    stem = f"prefix-{seed}"
    job = check_job(root, stem)
    require(job["name"] == "adaptive-" + stem, "Wrong job")
    lines = (root / f"{stem}.log").read_text().strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Missing completion"
    )
    rows = (json.loads(line[2:]) for line in lines if line.startswith("P "))
    cfg = next(rows)
    require(
        cfg[:2] == ["config", seed]
        and digest(cfg[2])
        and cfg[3:] == [SIGNAL, "NVIDIA RTX A6000", "2.6.0+cu124", "12.4", "2.2.2"],
        "Config mismatch",
    )
    runs = {arm: parse_arm(rows, arm) for arm in p.order(seed)}
    require(
        next(rows, None) is None and len({r["initial"] for r in runs.values()}) == 1,
        "Extra arms or unmatched start",
    )
    a, b = runs["8"], runs[p.GROW]
    require(a["boundary"] == b["boundary"], "Weights diverged before activation")
    for x, y in zip(a["curve"], b["curve"], strict=True):
        if x["step"] <= p.AFTER:
            require(
                (x["bpb"], x["accuracy"]) == (y["bpb"], y["accuracy"]),
                "Prefix score mismatch",
            )
    return dict(job=job, stream=cfg[2], runs=runs)


def read_all(root):
    trials = {s: read_seed(root, s) for s in p.SEEDS}
    require(
        len({x["stream"] for x in trials.values()})
        == len({x["runs"]["8"]["initial"] for x in trials.values()})
        == len(p.SEEDS),
        "Duplicate seed materials",
    )
    return trials


def primary(runs):
    eligible = [arm for arm in p.FIXED if runs[arm]["hit"] is not None]
    candidate = runs[p.GROW]
    if not eligible:
        return None, None, False
    best = min(eligible, key=lambda a: runs[a]["hit"]["time"])
    ref = runs[best]
    a, b = ref["curve"][-1], candidate["curve"][-1]
    ratio = ref["hit"]["time"] / candidate["hit"]["time"] if candidate["hit"] else None
    return (
        best,
        ratio,
        bool(
            ratio
            and ratio > 1
            and b["bpb"] <= a["bpb"]
            and b["accuracy"] >= a["accuracy"]
        ),
    )


def intervals(runs, fixed=p.FIXED, post=False):
    """Use only the last available check on [left,right) with common support."""
    curves = {k: runs[k]["curve"] for k in (*fixed, p.GROW)}
    left = max(c[0]["elapsed"] for c in curves.values())
    if post:
        left = max(
            left, next(x["elapsed"] for x in curves[p.GROW] if x["step"] > p.AFTER)
        )
    right = min(c[-1]["elapsed"] for c in curves.values())
    if right <= left:
        return
    grid = sorted(
        {
            x["elapsed"]
            for c in curves.values()
            for x in c
            if left <= x["elapsed"] <= right
        }
    )
    for start, end in zip(grid, grid[1:]):
        at = {
            k: next(x for x in reversed(c) if x["elapsed"] <= start)
            for k, c in curves.items()
        }
        best = min(fixed, key=lambda k: at[k]["bpb"])
        yield start, end, best, at[best], at[p.GROW]


def clock_gap(runs, fixed=p.FIXED, post=False):
    duration = 0.0
    integral = 0.0
    winners = {}
    for start, end, arm, ref, grow in intervals(runs, fixed, post):
        duration += end - start
        integral += (end - start) * (grow["bpb"] - ref["bpb"])
        winners[arm] = winners.get(arm, 0.0) + end - start
    return duration, integral / duration if duration else None, winners


def clock_csv(trials):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "seed",
            "fixed_set",
            "phase",
            "start_s",
            "end_s",
            "best_depth",
            "best_step",
            "best_bpb",
            "best_accuracy",
            "growth_depth",
            "growth_step",
            "growth_bpb",
            "growth_accuracy",
        ]
    )
    for seed, t in trials.items():
        for fixed, post in [(p.FIXED, False), *(((k,), True) for k in p.FIXED)]:
            for a, b, k, r, g in intervals(t["runs"], fixed, post):
                w.writerow(
                    [
                        seed,
                        "/".join(fixed),
                        "post" if post else "all",
                        a,
                        b,
                        k,
                        r["step"],
                        r["bpb"],
                        r["accuracy"],
                        g["depth"],
                        g["step"],
                        g["bpb"],
                        g["accuracy"],
                    ]
                )


def fmt(x, precision=3):
    return "—" if x is None else f"{x:.{precision}f}"


def ready(r):
    return fmt(r["hit"]["time"]) if r["hit"] else "miss"


def contrasts(trials):
    """Descriptive uncertainty on prespecified fixed comparisons, paired by seed."""

    def ci(values, log=False):
        result = interval(values, log=log)
        return (
            f"{result['estimate']:.4f} [{result['t_low']:.4f}, {result['t_high']:.4f}]"
        )

    out = [
        "",
        "## Paired development differences",
        "",
        "Growth minus fixed at 6,144 updates. Mean paired differences with descriptive 95% Student intervals over four seeds. Pass ratios divide fixed time by growth time and use geometric means and log-scale intervals. These exploratory intervals are unstable at this sample size. No multiplicity adjustment, equivalence claim or time-to-quality interpretation.",
        "",
        "| Reference | Pass ratio | Δ BPB | Δ accuracy (pp) | No worse on both |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in p.FIXED:
        logs = []
        loss = []
        acc = []
        for t in trials.values():
            a, b = t["runs"][k], t["runs"][p.GROW]
            logs.append(math.log(a["total"] / b["total"]))
            loss.append(b["curve"][-1]["bpb"] - a["curve"][-1]["bpb"])
            acc.append(100 * (b["curve"][-1]["accuracy"] - a["curve"][-1]["accuracy"]))
        ok = sum(x <= 0 and y >= 0 for x, y in zip(loss, acc, strict=True))
        out.append(
            f"| {k} | {ci(logs, True)} | {ci(loss)} | {ci(acc)} | {ok}/{len(trials)} |"
        )
    return out


def render(trials):
    wins = sum(primary(t["runs"])[2] for t in trials.values())
    out = [
        "# Growth versus five fixed prefixes",
        "",
        f"**Primary rule met in {wins}/{len(trials)} seeds.** Overall screen {'passed' if wins == len(p.SEEDS) else 'did not pass'}. The candidate activates the last four blocks after update 2,048. A win requires both models to reach ≤ 1.65 BPB and ≥ 69% accuracy together, a strictly earlier verified candidate checkpoint and no loss on either final metric relative to the fastest qualifying fixed depth.",
        "",
        "These are fresh paired seeds on previously used development data. All six arms within a seed share the same starting weights, 6,144 balanced batches, early initialization scheme and device. The eight-block prefix and growth arm must agree on every score through update 2,048 and on the weight hash just before activation. One time ratio per seed is possible only when both sides hit. No replacement of misses.",
        "",
        "| Seed | Fastest qualifying fixed | Fixed ready s | Growth ready s | Time ratio | Growth pass s | Win |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for seed, t in trials.items():
        r = t["runs"]
        best, ratio, win = primary(r)
        g = r[p.GROW]
        out.append(
            f"| {seed} | {best or 'none'} | {ready(r[best]) if best else 'miss'} | {ready(g)} | {fmt(ratio) + '×' if ratio else '—'} | {g['total']:.3f} | {win} |"
        )
    out += [
        "",
        "The fixed comparator is selected retrospectively per seed. Its time is a strong empirical reference. It is not a single deployable model. The same recipe was used at all depths and the study does not optimize the fixed baselines independently. Fixed prefixes retain the resident weights of all twelve blocks when saved.",
        "",
        "## BPB by wall clock",
        "",
        "![Stepwise development curves by seed](prefix.svg)",
        "",
        "Every check uses its own elapsed time. The common-support calculation uses the last available observation until the next check and ends at the earlier final observation. Final export is included in pass times above and excluded from curve endpoints. For the all-fixed reference, take the lowest BPB across five prefixes at each time. This can switch models without cost. Report the duration for which each depth supplies the reference.",
        "",
        "| Seed | Common span s | Mean growth minus best BPB | Leading depth and seconds |",
        "|---:|---:|---:|---|",
    ]
    for seed, t in trials.items():
        dur, gap, who = clock_gap(t["runs"])
        by = ", ".join(f"{k} ({v:.2f})" for k, v in who.items())
        out.append(f"| {seed} | {dur:.3f} | {fmt(gap, 5)} | {by or 'no overlap'} |")
    out += [
        "",
        "### After activation, by fixed competitor",
        "",
        "Each cell reports the time-weighted mean BPB difference and the seconds observed in common from the first check at twelve active blocks. Positive values favor the fixed model. A dash means no common time was observed. The intervals differ between columns.",
        "",
        "| Seed | vs 4 | vs 6 | vs 8 | vs 10 | vs 12 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, t in trials.items():
        cells = []
        for k in p.FIXED:
            span, gap, _ = clock_gap(t["runs"], (k,), True)
            cells.append(f"{gap:+.5f} ({span:.2f} s)" if gap is not None else "—")
        out.append(f"| {seed} | " + " | ".join(cells) + " |")
    out += [
        "",
        "## Equal updates, development endpoints",
        "",
        "| Arm | Median pass s | Median BPB | Median accuracy | Joint hits |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in p.ARMS:
        r = [t["runs"][k] for t in trials.values()]
        end = [x["curve"][-1] for x in r]
        out.append(
            f"| {k} | {median(x['total'] for x in r):.3f} | {median(x['bpb'] for x in end):.6f} | {100 * median(x['accuracy'] for x in end):.3f}% | {sum(bool(x['hit']) for x in r)}/{len(r)} |"
        )
    out += [
        "",
        *contrasts(trials),
        "",
        "## All outcomes in run order",
        "",
        "| Seed | Arm | Pass s | First joint step | Ready s | Final BPB | Accuracy | Peak MiB |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, t in trials.items():
        for k, r in t["runs"].items():
            end = r["curve"][-1]
            step = r["hit"]["step"] if r["hit"] else "—"
            out.append(
                f"| [{seed}](prefix-{seed}.log) | {k} | {r['total']:.3f} | {step} | {ready(r)} | {end['bpb']:.6f} | {100 * end['accuracy']:.3f}% | {r['peak'] / 2**20:.1f} |"
            )
    cost = sum(t["job"]["cost"] for t in trials.values())
    out += [
        "",
        f"Service cost USD {cost:.6f} before promotions. The four paired seeds share source data. Checks and bytes are not additional independent replicates. No held-out quality, statistical equivalence or scale claim.",
        "",
        "[Separate two-point sensitivity analysis](tolerance.md) · [Prespecified design](../../prefix_protocol.md) · [Training](../../prefix_train.py) · [Clock intervals](prefix.csv) · [Repeatability](attention.md)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    trials = read_all(args.root)
    if args.csv:
        clock_csv(trials)
    else:
        print(render(trials))
