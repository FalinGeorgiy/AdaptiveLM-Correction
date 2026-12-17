"""Audit gradient choices and rebuild verified comparisons without ML dependencies."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import gradient_plan as g
from replay_report import paired_interval
from small_report import digest
from stream_report import require

TIMEOUT = {"pilot": 600, "code": 1300, "billion": 2180}
LABEL = {
    "pilot": "1.40M parameters, byte pilot",
    "code": "297M parameters, code tokens",
    "billion": "1.024B parameters, code tokens",
}
VOCAB = "cea309653790a451b22fa8b146cb091f1e63ce548ab73daf3d37d62a9c0f10f6"
SIGNAL = "493312e09b2ce202e1459c2605d02d20e53158862a8de1d6a90ff1ac0fd2b8c6"
BYTE = "35403f0b085536b45752a0e691b6a40d82cd873acefebdb2f81ce5d247695de8"


def parse_arm(rows, size, arm, initial):
    _, depth, _, n, k, *_ = g.SIZES[size]
    d = int(arm) if arm.isdigit() else depth
    tag, key, sha, count, setup = next(rows)
    require(
        (tag, key, sha, count) == ("start", arm, initial, g.param_count(size, d))
        and 0 < setup < math.inf,
        "Wrong arm start",
    )
    routes = Counter()
    counts = [0] * depth
    records = []
    last = setup
    work = 0.0
    exports = set()
    target = None
    for a in range(0, n, g.PERIOD):
        step = a + g.PERIOD
        tag, key, i, bpb, acc, work_s, fit, elapsed, ckpt, choice, scores = next(rows)
        require(
            (tag, key, i) == ("point", arm, step)
            and 0 <= bpb < math.inf
            and 0 <= acc <= 1
            and last < fit <= elapsed < math.inf
            and work < work_s
            and work_s - work <= fit - last + 1e-8,
            "Invalid measurement",
        )
        if arm == "grad":
            require(
                len(scores) == depth and tuple(choice) == g.select(scores, k),
                "Gradient choice mismatch",
            )
        else:
            require(choice == scores == [], "Unexpected gradient probes")
        for lo, hi, route in g.segments(size, arm, a, tuple(choice)):
            routes[route] += hi - lo
            for j in route:
                counts[j] += hi - lo
        if step in (n // 2, n):
            require(
                digest(ckpt) and ckpt != sha and ckpt not in exports and elapsed > fit,
                "Missing export",
            )
            exports.add(ckpt)
            if target is None and g.target(size, bpb, acc):
                target = elapsed
        else:
            require(ckpt is None, "Unexpected export")
        last, work = elapsed, work_s
        records.append(
            dict(
                step=step,
                bpb=bpb,
                accuracy=acc,
                updates=work,
                fit=fit,
                elapsed=elapsed,
                sha=ckpt,
                route=choice,
                scores=scores,
            )
        )
    tag, key, counters, captures, peak, total = next(rows)
    require(
        (tag, key) == ("end", arm)
        and counters == counts
        and 0 < peak <= 48 * 2**30
        and last <= total < math.inf,
        "Wrong update counts or time",
    )
    require(
        captures == [[list(route), steps, 1] for route, steps in routes.items()],
        "Route or graph mismatch",
    )
    return dict(
        params=count,
        counts=counts,
        graphs=len(routes),
        curve=records,
        total=total,
        updates=work,
        peak=peak,
        target=target,
        accuracy=acc,
        bpb=bpb,
        sha=ckpt,
    )


def parse(text, size, seed):
    lines = text.strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Incomplete GPU log"
    )
    rows = (json.loads(line[2:]) for line in lines if line.startswith("G "))
    config = next(rows)
    require(
        config[:3] == ["config", size, seed]
        and config[7:] == ["NVIDIA RTX A6000", "2.6.0+cu124", "2.2.2"]
        and digest(config[3])
        and digest(config[6]),
        "Wrong configuration",
    )
    stream, signal, meta, initial = config[3:7]
    n = g.SIZES[size][2] * g.SIZES[size][3]
    if size == "pilot":
        require(signal == BYTE and meta == [n * 128, 32768], "Byte mismatch")
    else:
        require(
            signal == SIGNAL and meta[1:] == [21978, VOCAB] and n <= meta[0] <= n * 128,
            "Token mismatch",
        )
    runs = {arm: parse_arm(rows, size, arm, initial) for arm in g.order(size, seed)}
    require(
        next(rows, None) is None
        and sum(runs["grad"]["counts"]) == sum(runs["prefix"]["counts"]),
        "Work mismatch or extra arms",
    )
    k = g.SIZES[size][4]
    same = all(x["route"] == list(range(k)) for x in runs["grad"]["curve"])
    if same:
        require(
            runs["grad"]["sha"] == runs["prefix"]["sha"], "Identical routes diverged"
        )
    return dict(stream=stream, initial=initial, meta=meta, runs=runs)


def trial(root, size, seed):
    name = f"{size}-{seed}"
    job = json.loads((root / (name + ".json")).read_text())
    require(
        job["state"] == "succeeded"
        and job["exit"] == 0
        and job["gpu"] == "rtx_a6000"
        and job["timeout"] == TIMEOUT[size]
        and job["name"] == "adaptive-grad-" + name
        and digest(job["digest"])
        and 0 <= job["cost"] <= math.ceil(job["timeout"] * 0.8 / 3600 * 1e6) / 1e6,
        "Job mismatch",
    )
    return dict(**parse((root / (name + ".log")).read_text(), size, seed), job=job)


def read_all(root, size):
    seeds = g.SEEDS[:1] if size == "pilot" else g.SEEDS
    trials = {s: trial(root, size, s) for s in seeds}
    for key in ("stream", "initial"):
        require(
            len({t[key] for t in trials.values()}) == len(seeds),
            "Duplicate state or stream",
        )
    return trials


def controls(r):
    return [k for k in r if k.isdigit()]


def drop(r, k):
    return max(r[j]["accuracy"] for j in controls(r)) - r[k]["accuracy"]


def ok(r, k):
    return drop(r, k) <= g.DROP + 1e-12


def best(r):
    return min((j for j in controls(r) if ok(r, j)), key=lambda j: r[j]["total"])


def fastest_hit(r):
    return min(
        (j for j in controls(r) if r[j]["target"] is not None),
        key=lambda j: r[j]["target"],
        default=None,
    )


def win(r, k="grad"):
    return ok(r, k) and r[k]["total"] < r[best(r)]["total"]


def summary(data, size):
    info = {}
    runs = [v["runs"] for v in data.values()]
    for k in g.fixed(size) + ("prefix", "grad"):
        metrics = {
            v: median(r[k][v] for r in runs)
            for v in ("total", "updates", "peak", "accuracy", "bpb", "params")
        }
        info[k] = dict(
            **metrics,
            worst=max(drop(r, k) for r in runs),
            ok=sum(ok(r, k) for r in runs),
            wins=sum(win(r, k) for r in runs),
            hits=sum(r[k]["target"] is not None for r in runs),
            vs_best=median(r[best(r)]["total"] / r[k]["total"] for r in runs),
            vs_full=median(r[g.fixed(size)[-1]]["total"] / r[k]["total"] for r in runs),
        )
    return info


def csv_rows(data, mode):
    w = csv.writer(sys.stdout, lineterminator="\n")
    if mode == "routes":
        w.writerow(["seed", "period_start", "block_zero_based", "score", "selected"])
        for s, t in data.items():
            for x in t["runs"]["grad"]["curve"]:
                for i, v in enumerate(x["scores"]):
                    w.writerow([s, x["step"] - g.PERIOD, i, v, int(i in x["route"])])
    else:
        w.writerow(
            [
                "seed",
                "arm",
                "step",
                "accuracy",
                "bpb",
                "updates_s",
                "fit_s",
                "elapsed_s",
                "verified_sha256",
            ]
        )
        for s, t in data.items():
            for k, v in t["runs"].items():
                for x in v["curve"]:
                    w.writerow(
                        [
                            s,
                            k,
                            *[
                                x[j]
                                for j in (
                                    "step",
                                    "accuracy",
                                    "bpb",
                                    "updates",
                                    "fit",
                                    "elapsed",
                                    "sha",
                                )
                            ],
                        ]
                    )


def comparison(data, size):
    runs = [v["runs"] for v in data.values()]
    out = [
        "",
        "## What did the gradient choice add?",
        "",
        "Reference time divided by gradient time. Above one favors gradient routing on duration. Quality differences are gradient minus reference. Intervals use Student t on the log ratios across paired seeds. With three seeds the intervals are descriptive, unadjusted for model selection and highly uncertain. No interval is reported for the single pilot.",
        "",
        "| Reference | Median ratio | Geometric ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB | Faster |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("prefix", "best", *g.fixed(size)):
        pairs = [(r["grad"], r[best(r) if k == "best" else k]) for r in runs]
        ratios = [b["total"] / a["total"] for a, b in pairs]
        ci = "—"
        if len(pairs) >= 3:
            est, lo, hi = paired_interval(ratios)
            ci = f"{est:.3f} [{lo:.3f}, {hi:.3f}]"
        da = median(100 * (a["accuracy"] - b["accuracy"]) for a, b in pairs)
        db = median(a["bpb"] - b["bpb"] for a, b in pairs)
        out.append(
            f"| {k} | {median(ratios):.3f}× | {ci} | {da:+.3f} | {db:+.5f} | {sum(t > 1 for t in ratios)}/{len(runs)} |"
        )
    return out


def all_outcomes(data, size):
    out = ["", "## All endpoints in execution order"]
    for seed, t in data.items():
        r = t["runs"]
        x = r["grad"]
        floor = 100 * (max(r[k]["accuracy"] for k in controls(r)) - g.DROP)
        choices = [v["route"] for v in x["curve"]]
        shifts = sum(a != b for a, b in zip(choices, choices[1:]))
        totals = sum(x["counts"])
        always = list(range(g.SIZES[size][4]))
        out += [
            "",
            f"### Seed {seed}",
            "",
            f"[Log]({size}-{seed}.log) · [Job]({size}-{seed}.json) · {t['meta'][0]:,} valid training targets · {t['meta'][1]:,} development targets · accuracy floor {floor:.3f}% · fastest eligible fixed **{best(r)}** · gradient win **{win(r)}**.",
            "",
            f"Gradient routing used {x['graphs'] - 1} different sparse masks over {len(choices)} periods. It changed masks {shifts} times and selected a non-prefix mask in {sum(c != always for c in choices)} periods. Both intermittent arms made {totals:,} training block calls. The following counts are actual optimizer updates by block in index order.",
            "",
            ", ".join(map(str, x["counts"])) + ".",
            "",
            "| Arm | Update s | Pass s | BPB | Accuracy | Loss (pp) | Within 2 pp | Earliest verified hit s |",
            "|---|---:|---:|---:|---:|---:|---|---:|",
        ]
        for k, v in r.items():
            target = "Miss" if v["target"] is None else f"{v['target']:.3f}"
            out.append(
                f"| {k} | {v['updates']:.3f} | {v['total']:.3f} | {v['bpb']:.5f} | {100 * v['accuracy']:.3f}% | {100 * drop(r, k):+.3f} | {ok(r, k)} | {target} |"
            )
    return out


def render(data, size):
    stats = summary(data, size)
    runs = [v["runs"] for v in data.values()]
    n = len(runs)
    w, depth, batch, steps, k, lr, bpb, acc = g.SIZES[size]
    count = stats["grad"]["wins"]
    out = [
        f"# {LABEL[size]} · gradient routing",
        "",
        f"**Primary wins {count}/{n}.** The gradient controller must satisfy the final accuracy allowance and finish strictly earlier than the fastest eligible fixed model on every seed. The comparator can vary by seed. The ranking is exploratory and uses development data only.",
        "",
        f"One RTX A6000 per paired allocation. Width {w:,}, {depth} blocks, AdamW peak LR {lr}, batch {batch}, {steps:,} updates, deterministic CUDA Graphs. Fixed models retain only their active layers for training and export. The intermittent arms use {k} blocks except for {steps // g.PERIOD * g.PULSE + g.FINISH} full updates. They evaluate and export all {depth} blocks. The first block is always retained. Grad chooses the others from AdamW moments. Prefix always keeps the first {k}.",
        "",
        "Pass times include model copying, graph construction, routing, scoring, both saves, clearing, reloading and rescoring. Shared startup, data preparation and a disposable warm-up are excluded. Peak is PyTorch allocated memory including the GPU base copy. These are medians, except for the worst loss and counts. BPB is shown separately from the two-point floor.",
        "",
        "| Arm | Parameters at export | Pass s | Updates s | BPB | Accuracy | Worst loss (pp) | Eligible | Peak GiB | vs full | vs fastest eligible fixed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, v in stats.items():
        out.append(
            f"| {a} | {v['params']:,} | {v['total']:.3f} | {v['updates']:.3f} | {v['bpb']:.5f} | {v['accuracy'] * 100:.3f}% | {100 * v['worst']:+.3f} | {v['ok']}/{n} | {v['peak'] / 2**30:.2f} | {v['vs_full']:.3f}× | {v['vs_best']:.3f}× |"
        )
    out += [
        "",
        f"![Gradient comparisons and masks]({size}.svg)",
        "",
        "## Time to the joint checkpoint target",
        "",
        f"Require BPB ≤ {bpb:.2f} and accuracy ≥ {100 * acc:.0f}%. Only steps {steps // 2:,} and {steps:,} include verified checkpoints. Use the first qualifying checkpoint for each arm. The fastest fixed hit is selected independently from the pass-time comparator. Misses have no time ratio. No interpolation or inference about convergence.",
        "",
        "| Seed | Fastest fixed hit | Fixed s | Grad s | Prefix s | Fixed / grad |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return "Miss" if x is None else f"{x:.3f}"

    for seed, t in data.items():
        r = t["runs"]
        ref = fastest_hit(r)
        tf = r[ref]["target"] if ref else None
        tg = r["grad"]["target"]
        ratio = f"{tf / tg:.3f}×" if tf and tg else "—"
        out.append(
            f"| {seed} | {ref or '—'} | {fmt(tf)} | {fmt(tg)} | {fmt(r['prefix']['target'])} | {ratio} |"
        )
    out += comparison(data, size)
    out += all_outcomes(data, size)
    out += [
        "",
        f"Service cost USD {sum(t['job']['cost'] for t in data.values()):.6f} before promotions. This experiment evaluates short training on the signal split. It does not measure held-out code generation or a full pretraining run.",
        "",
        f"[Protocol](../../gradient_protocol.md) · [Code](../../gradient_train.py) · [Every check]({size}.csv) · [Every score and mask]({size}-routes.csv)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("size", choices=tuple(g.SIZES))
    ap.add_argument("--csv", choices=("routes", "curve"))
    args = ap.parse_args()
    data = read_all(args.root, args.size)
    if args.csv:
        csv_rows(data, args.csv)
    else:
        print(render(data, args.size))
