"""Verify every selective graph, AdamW count, input hash and paired outcome."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import selective_plan as p
from replay_report import check_job
from research import interval
from small_report import digest
from stream_report import require

ENV = ["NVIDIA RTX A6000", "2.6.0+cu124", "12.4", "2.2.2"]


def parameters(size):
    w, _, vocab, *_ = p.SIZES[size]
    return 12 * (12 * w * w + 9 * w) + w * (2 * vocab + 130)


def read_arm(records, arm, n, period):
    tag, name, initial, setup = next(records)
    require(
        tag == "start" and name == arm and digest(initial) and 0 < setup < math.inf,
        "Wrong arm start",
    )
    curve = []
    last = setup
    work = 0.0
    for i in range(period, n + 1, period):
        row = next(records)
        require(
            row[:4] == ["point", arm, i, p.evaluation_depth(arm)],
            "Depth or check mismatch",
        )
        bpb, acc, updates, elapsed = row[4:]
        require(
            0 <= bpb < math.inf
            and 0 <= acc <= 1
            and last < elapsed < math.inf
            and work < updates
            and updates - work <= elapsed - last + 1e-8,
            "Invalid measurement",
        )
        curve.append(
            dict(step=i, bpb=bpb, accuracy=acc, updates=updates, elapsed=elapsed)
        )
        last, work = elapsed, updates
    tag, name, sha, fit, total, peak, counts, traces = next(records)
    require(
        tag == "end"
        and name == arm
        and digest(sha)
        and sha != initial
        and last <= fit < total < math.inf
        and 0 < peak <= 48 * 2**30,
        "Invalid export",
    )
    require(counts == p.counts(arm, n), "Incorrect AdamW history")
    expected = Counter(p.phase(arm, i, n) for i in range(1, n + 1))
    require(
        traces == [[d, f, v, 1] for (d, f), v in expected.items()],
        "Route or graph mismatch",
    )
    return dict(
        initial=initial,
        sha=sha,
        setup=setup,
        curve=curve,
        updates=work,
        fit=fit,
        total=total,
        peak=peak,
        bpb=bpb,
        accuracy=acc,
    )


def parse(text, size, seed):
    lines = text.strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1,
        "Incomplete allocation",
    )
    records = (json.loads(line[2:]) for line in lines if line.startswith("U "))
    head = next(records)
    _, _, _, batch, n, period, _ = p.SIZES[size]
    require(
        head[:3] == ["config", size, seed]
        and digest(head[3])
        and digest(head[4])
        and head[5] == parameters(size)
        and head[7:] == ENV,
        "Wrong input config",
    )
    meta = head[6]
    if size == "small":
        require(
            meta == [50331648, 32768]
            and head[4]
            == "35403f0b085536b45752a0e691b6a40d82cd873acefebdb2f81ce5d247695de8",
            "Small data mismatch",
        )
    else:
        require(
            len(meta) == 3
            and batch * n <= meta[0] <= batch * n * 128
            and meta[1] == 21978
            and meta[2]
            == "cea309653790a451b22fa8b146cb091f1e63ce548ab73daf3d37d62a9c0f10f6"
            and head[4]
            == "493312e09b2ce202e1459c2605d02d20e53158862a8de1d6a90ff1ac0fd2b8c6",
            "Invalid token accounting",
        )
    runs = {k: read_arm(records, k, n, period) for k in p.order(seed)}
    require(
        next(records, None) is None
        and len({r["initial"] for r in runs.values()}) == 1
        and len({r["sha"] for r in runs.values()}) == len(runs),
        "Extra paths, unmatched start or duplicate outcome",
    )
    require(
        [
            (r["bpb"], r["accuracy"])
            for r in runs["freeze"]["curve"]
            if r["step"] <= n // 8
        ]
        == [
            (r["bpb"], r["accuracy"])
            for r in runs["12"]["curve"]
            if r["step"] <= n // 8
        ],
        "Different trajectories before freezing",
    )
    return dict(stream=head[3], signal=head[4], meta=meta, runs=runs)


def trial(root, size, seed):
    stem = f"{size}-{seed}"
    job = check_job(root, stem)
    prefix = "select" if size == "small" else "lex"
    require(job["name"] == f"adaptive-{prefix}-{seed}", "Job name mismatch")
    return dict(**parse((root / f"{stem}.log").read_text(), size, seed), job=job)


def read_all(root, size):
    data = {s: trial(root, size, s) for s in p.SEEDS}
    require(
        len({v["stream"] for v in data.values()})
        == len({v["runs"]["6"]["initial"] for v in data.values()})
        == 4,
        "Repeated seed or stream",
    )
    require(
        len({(v["signal"], *v["meta"][1:]) for v in data.values()}) == 1,
        "Unmatched evaluation or vocabulary",
    )
    return data


def drop(r, k):
    return max(r[a]["accuracy"] for a in p.FIXED) - r[k]["accuracy"]


def eligible(r, k):
    return drop(r, k) <= p.DROP + 1e-12


def best(r):
    return min((a for a in p.FIXED if eligible(r, a)), key=lambda a: r[a]["total"])


def win(r, k):
    return eligible(r, k) and r[k]["total"] < r[best(r)]["total"]


def summary(data):
    runs = [t["runs"] for t in data.values()]
    stats = {}
    for k in p.ARMS:
        info = {
            v: median(r[k][v] for r in runs)
            for v in ("accuracy", "bpb", "updates", "fit", "total", "peak")
        }
        for other in ("6", "10", "12", "best"):
            info["ratio_" + other] = median(
                r[best(r) if other == "best" else other]["total"] / r[k]["total"]
                for r in runs
            )
        stats[k] = dict(
            **info,
            worst=max(drop(r, k) for r in runs),
            ok=sum(eligible(r, k) for r in runs),
            wins=sum(win(r, k) for r in runs),
        )
    choice = min(
        (k for k in p.ARMS if stats[k]["ok"] == len(runs)),
        key=lambda k: stats[k]["total"],
        default=None,
    )
    return stats, choice


def csv_rows(data):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "seed",
            "arm",
            "step",
            "evaluation_depth",
            "update_seconds",
            "elapsed_seconds",
            "bpb",
            "accuracy",
        ]
    )
    for seed, t in data.items():
        for k, r in t["runs"].items():
            for x in r["curve"]:
                w.writerow(
                    [
                        seed,
                        k,
                        x["step"],
                        p.evaluation_depth(k),
                        x["updates"],
                        x["elapsed"],
                        x["bpb"],
                        x["accuracy"],
                    ]
                )


def equal_time(r, k, ref):
    a, b = r[k]["curve"], r[ref]["curve"]
    left = max(a[0]["elapsed"], b[0]["elapsed"])
    right = min(a[-1]["elapsed"], b[-1]["elapsed"])
    if left >= right:
        return None
    stamps = sorted({x["elapsed"] for x in a + b if left <= x["elapsed"] <= right})
    gap = 0.0
    for start, end in zip(stamps, stamps[1:]):
        x = next(v for v in reversed(a) if v["elapsed"] <= start)
        y = next(v for v in reversed(b) if v["elapsed"] <= start)
        gap += (x["bpb"] - y["bpb"]) * (end - start)
    return gap / (right - left)


def clock_notes(data):
    out = [
        "",
        "## Secondary curve diagnostic",
        "",
        "Time-weighted mean BPB difference from fixed six and ten over pairwise common support. Use the latest recorded score at the start of each interval. Stop at the earlier last check. Positive differences indicate higher BPB for the candidate. A dash means no common interval. The compared clock ranges can differ. The final pass rule above remains primary.",
        "",
        "| Seed | Candidate | Δ BPB vs 6 | Δ BPB vs 10 |",
        "|---:|---|---:|---:|",
    ]
    for seed, t in data.items():
        for k in p.SELECTIVE:
            vals = [equal_time(t["runs"], k, a) for a in ("6", "10")]
            out.append(
                f"| {seed} | {k} | "
                + " | ".join("—" if gap is None else f"{gap:+.5f}" for gap in vals)
                + " |"
            )
    return out


def render(data, size):
    stats, pick = summary(data)
    runs = [t["runs"] for t in data.values()]
    n = len(runs)
    label = "next-byte" if size == "small" else "next-token"
    total = sum(t["job"]["cost"] for t in data.values())
    w, heads, vocab, batch, steps, period, peak = p.SIZES[size]
    out = [
        f"# Selective updates at {parameters(size):,} parameters",
        "",
        f"**Primary every8 rule passed {stats['every8']['wins']}/{n} paired seeds.** Overall decision requires every seed. The fastest single method by median pass time among those within the allowance on every seed was **{pick or 'none'}**. This secondary ranking needs fresh confirmation.",
        "",
        f"Each seed shares an initialization and training stream across all arms. Width {w}, {heads} heads, 12 resident blocks, vocabulary {vocab:,}. AdamW peak LR {peak}, batch {batch}, {steps:,} updates, checks every {period}. All arms use deterministic algorithms and CUDA Graphs on an RTX A6000. Accuracy measures {label} predictions. The floor is two absolute percentage points below the best fixed endpoint accuracy for the same seed. No BPB filter in the primary rule.",
        "",
        "Fixed numbers indicate the active prefix for training and evaluation. The every8 and every4 runs activate all blocks every eighth or fourth update and four otherwise. Freeze trains everything for one eighth of the run and then only the last two blocks, output normalization and output head. All three candidates use all twelve blocks for evaluation. Each checkpoint stores the entire resident state.",
        "",
        "| Arm | Median pass s | Updates s | Median BPB | Median accuracy | Worst loss (pp) | Within 2 pp | Beats fastest eligible fixed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in stats.items():
        wins = f"{s['wins']}/{n}" if k in p.SELECTIVE else "—"
        out.append(
            f"| {k} | {s['total']:.3f} | {s['updates']:.3f} | {s['bpb']:.6f} | {100 * s['accuracy']:.3f}% | {100 * s['worst']:.3f} | {s['ok']}/{n} | {wins} |"
        )
    out += [
        "",
        f"![Development BPB versus time]({size}.svg)",
        "",
        "## Within-seed verified pass ratios",
        "",
        "Divide the reference time by the candidate time, then take the median across seeds. Above one favors the candidate on duration alone. The best comparator is the fastest fixed prefix meeting the accuracy allowance on that seed. No ratio can turn a quality miss into a win. Peak is the median PyTorch allocation before export. Fit includes all checks but excludes final export.",
        "",
        "| Arm | vs 6 | vs 10 | vs 12 | vs best | Median fit s | Peak MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in stats.items():
        out.append(
            f"| {k} | {s['ratio_6']:.3f}× | {s['ratio_10']:.3f}× | {s['ratio_12']:.3f}× | {s['ratio_best']:.3f}× | {s['fit']:.3f} | {s['peak'] / 2**20:.1f} |"
        )
    out += [
        "",
        "## Candidate differences versus the fastest qualifying fixed depth",
        "",
        "Descriptive 95% Student intervals over four paired seeds. Use the geometric mean for ratios and the arithmetic mean for differences. The comparator may vary by seed. The intervals are unstable at this sample size. They are not adjusted for multiple comparisons and cannot establish equivalence.",
        "",
        "| Arm | Verified time ratio | Δ BPB | Δ accuracy (pp) |",
        "|---|---:|---:|---:|",
    ]

    def ci(xs, log=False):
        a = interval(xs, log)
        return f"{a['estimate']:.4f} [{a['t_low']:.4f}, {a['t_high']:.4f}]"

    for k in p.SELECTIVE:
        pairs = [(r[best(r)], r[k]) for r in runs]
        ratio = ci([math.log(a["total"] / b["total"]) for a, b in pairs], True)
        bp = ci([b["bpb"] - a["bpb"] for a, b in pairs])
        acc = ci([100 * (b["accuracy"] - a["accuracy"]) for a, b in pairs])
        out.append(f"| {k} | {ratio} | {bp} | {acc} |")
    if size == "small":
        out += [
            "",
            "### Additional joint checks on the small study",
            "",
            "Seeds with at least one observation at or below 1.65 BPB and at or above 67% accuracy. Only the final state is exported. There is no verified time to this target.",
            "",
            ", ".join(
                f"{k} ({sum(any(x['bpb'] <= 1.65 and x['accuracy'] >= 0.67 for x in r[k]['curve']) for r in runs)}/{n})"
                for k in p.ARMS
            )
            + ".",
        ]
    else:
        out += [
            "",
            "### Exposure",
            "",
            "Training uses only 8,192 lexical windows per arm. Positions after the last valid prediction are padded and ignored by scoring. Token accuracy depends on the vocabulary. The larger model is at an early stage of learning. No token, BPB or timing ratio is comparable across the two studies without accounting for the changed task, shape, LR and budget. [Tokenization](../../selective_tokens.md)",
        ]
    out += clock_notes(data)
    out += ["", "## All outcomes in run order"]
    for seed, t in data.items():
        runs = t["runs"]
        threshold = max(runs[k]["accuracy"] for k in p.FIXED) - p.DROP
        out += [
            "",
            f"### Seed {seed}",
            "",
            "[Log]("
            + size
            + f"-{seed}.log) · [Job]({size}-{seed}.json) · {t['meta'][0]:,} training targets · {t['meta'][1]:,} validation targets · floor {100 * threshold:.3f}% · fastest eligible fixed {best(runs)}.",
            "",
            "| Arm | Update s | Fit s | Through reload s | BPB | Accuracy | Loss (pp) | Eligible |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for k, r in runs.items():
            out.append(
                f"| {k} | {r['updates']:.3f} | {r['fit']:.3f} | {r['total']:.3f} | {r['bpb']:.6f} | {100 * r['accuracy']:.3f}% | {100 * drop(runs, k):.3f} | {eligible(runs, k)} |"
            )
    out += [
        "",
        f"Service cost USD {total:.6f} before promotions. Within-arm times include setup, fingerprints, capture, switching, development checks and final export with reload and rescoring. Shared startup, data preparation, CPU base creation and disposable warm-up are excluded.",
        "",
        f"[Frozen protocol](../../selective_protocol.md) · [Training](../../selective_train.py) · [All checks]({size}.csv)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("size", choices=tuple(p.SIZES))
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    data = read_all(args.root, args.size)
    if args.csv:
        csv_rows(data)
    else:
        print(render(data, args.size))
