"""Audit every block choice, recorded score, stream, route and checkpoint."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import tall_plan as t
from gradient_plan import select
from gradient_report import best, drop, fastest_hit, ok, win
from replay_report import paired_interval
from small_report import digest
from stream_report import require


def parameters(arm):
    w = t.WIDTH
    depth = int(arm) if arm.isdigit() else t.DEPTH
    return depth * (12 * w * w + 9 * w) + w * (8192 + 130)


def check_meta(meta):
    vocab, train, val, train_bytes, dev_bytes, tr, va, pools, removed = meta
    require(
        vocab == t.VOCAB_SHA
        and train == "c808a730cf7a56b4afe780a910d6a0d15b48be204cfe3e17563757fa2ad15107"
        and val == "1e418d6938fffaed2f51eb6e1e6814b9cafa4be1b8eaaf1aa753b10c3a6d6ba7"
        and train_bytes == 138907448
        and dev_bytes == 177426
        and tr == [174138, 138642, 110460, 228889, 53867, 80436]
        and va == [204, 180, 195, 239, 78, 128],
        "Corpus metadata",
    )
    require(
        pools == [532867, 37286, 630956, 36860] and removed == 19813, "Corpus sizes"
    )
    for parts, n in [(tr, t.N * t.BATCH), (va, 1024)]:
        require(
            len(parts) == 6
            and min(parts) > 0
            and sum(parts) == n
            and parts[0] + parts[1] + parts[5] == n // 2,
            "Source balance",
        )


def parse_arm(rows, arm, initial):
    tag, name, sha, params, setup = next(rows)
    require(
        (tag, name, sha, params) == ("start", arm, initial, parameters(arm))
        and 0 < setup < math.inf,
        "Wrong arm start",
    )
    routes = Counter()
    counts = [0] * t.DEPTH
    prev = setup
    work = 0.0
    exports = set()
    curve = []
    target = None
    for a in range(0, t.N, t.PERIOD):
        step = a + t.PERIOD
        tag, key, i, bpb, acc, work_s, fit, elapsed, ckpt, mask, scores = next(rows)
        require(
            (tag, key, i) == ("point", arm, step)
            and 0 <= bpb < math.inf
            and 0 <= acc <= 1
            and prev < fit <= elapsed < math.inf
            and work < work_s
            and work_s - work <= fit - prev + 1e-8,
            "Invalid measurement",
        )
        if arm == "grad":
            require(
                len(scores) == t.DEPTH and tuple(mask) == select(scores, 2),
                "Score or mask mismatch",
            )
        else:
            require(scores == mask == [], "Unexpected scores")
        for lo, hi, route in t.intervals(arm, a, tuple(mask)):
            routes[route] += hi - lo
            for j in route:
                counts[j] += hi - lo
        if step % t.SAVE == 0:
            require(
                digest(ckpt) and ckpt != sha and ckpt not in exports and fit < elapsed,
                "Unverified checkpoint",
            )
            exports.add(ckpt)
            if target is None and t.target(bpb, acc):
                target = elapsed
        else:
            require(ckpt is None, "Unexpected export")
        prev, work = elapsed, work_s
        curve.append(
            dict(
                step=step,
                bpb=bpb,
                accuracy=acc,
                updates=work,
                fit=fit,
                elapsed=elapsed,
                sha=ckpt,
                route=mask,
                scores=scores,
            )
        )
    tag, key, actual, captures, peak, total = next(rows)
    require(
        (tag, key) == ("end", arm)
        and actual == counts
        and 0 < peak <= 48 * 2**30
        and prev <= total < math.inf,
        "Invalid counters or clock",
    )
    require(
        captures == [[list(route), z, 1] for route, z in routes.items()],
        "Route or graph mismatch",
    )
    return dict(
        params=params,
        counts=counts,
        graphs=len(routes),
        curve=curve,
        total=total,
        updates=work,
        peak=peak,
        target=target,
        accuracy=acc,
        bpb=bpb,
        sha=ckpt,
    )


def parse(text, seed):
    lines = text.strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Incomplete GPU log"
    )
    rows = (json.loads(line[2:]) for line in lines if line.startswith("T "))
    tag, key, stream, meta, initial, device, version, np = next(rows)
    require(
        (tag, key, version, np) == ("config", seed, "2.6.0+cu124", "2.2.2")
        and device == "NVIDIA RTX 6000 Ada Generation"
        and digest(stream)
        and digest(initial),
        "Wrong configuration",
    )
    check_meta(meta)
    runs = {a: parse_arm(rows, a, initial) for a in t.order(seed)}
    require(
        next(rows, None) is None
        and sum(runs["grad"]["counts"]) == sum(runs["prefix"]["counts"]) == 44288,
        "Work or arm count",
    )
    if all(v["route"] == [0, 1] for v in runs["grad"]["curve"]):
        require(
            runs["grad"]["sha"] == runs["prefix"]["sha"], "Identical policy diverged"
        )
    return dict(stream=stream, initial=initial, meta=meta, device=device, runs=runs)


def trial(root, seed):
    job = json.loads((root / f"{seed}.json").read_text())
    require(
        job["name"] == f"adaptive-tall-{seed}"
        and job["state"] == "succeeded"
        and job["exit"] == 0
        and job["timeout"] == 3600
        and job["gpu"] == "rtx_6000_ada"
        and job["image"] == "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime"
        and digest(job["digest"])
        and 0 <= job["cost"] <= 1.5,
        "Job metadata",
    )
    return dict(**parse((root / f"{seed}.log").read_text(), seed), job=job)


def read_all(root):
    data = {s: trial(root, s) for s in t.SEEDS}
    first = data[t.SEEDS[0]]
    require(
        all(
            v["meta"] == first["meta"]
            and v["device"] == first["device"]
            and v["job"]["gpu"] == first["job"]["gpu"]
            for v in data.values()
        ),
        "Different datasets or devices",
    )
    require(
        len({x["stream"] for x in data.values()})
        == len({x["initial"] for x in data.values()})
        == len(data),
        "Duplicate streams or weights",
    )
    return data


def three(r, a="grad"):
    return (
        r["24"]["total"] >= 3 * r[a]["total"]
        and r["24"]["accuracy"] - r[a]["accuracy"] <= t.DROP + 1e-12
    )


def summary(data):
    runs = [v["runs"] for v in data.values()]
    stats = {}
    for k in t.ARMS:
        info = {
            v: median(r[k][v] for r in runs)
            for v in ("total", "updates", "accuracy", "bpb", "peak", "params")
        }
        stats[k] = dict(
            **info,
            worst=max(drop(r, k) for r in runs),
            ok=sum(ok(r, k) for r in runs),
            three=sum(three(r, k) for r in runs),
            wins=sum(win(r, k) for r in runs),
            hits=sum(r[k]["target"] is not None for r in runs),
            vs_full=median(r["24"]["total"] / r[k]["total"] for r in runs),
            vs_best=median(r[best(r)]["total"] / r[k]["total"] for r in runs),
        )
    return stats


def render(data):
    stats = summary(data)
    runs = [v["runs"] for v in data.values()]
    n = len(runs)
    first = next(iter(data.values()))
    a, p = stats["grad"], stats["prefix"]
    out = [
        "# 100,663,296 code tokens per arm",
        "",
        f"**Threefold pass test against all 24 layers** · gradient {a['three']}/{n}, prefix {p['three']}/{n}. **Strict wins over the fastest qualifying fixed depth** · gradient {a['wins']}/{n}, prefix {p['wins']}/{n}. The registered decision requires all three paired seeds. Each comparison includes the entire pass through the eighth verified export.",
        "",
        f"All measurements used {first['device']}. The full model contains {parameters('24'):,} parameters. AdamW, CUDA Graphs, 12,288 updates at 8,192 targets per step. Shared initial state and batch order within each seed. The gradient policy uses block one plus one chosen block. The prefix policy uses the first two blocks. Both train all blocks on the same 896 steps and score the full network. Compact controls retain only their active layers.",
        "",
        "Time and scores are medians. Ratios divide reference time by candidate time within each seed before taking the median. A ratio above one means the candidate took less time. The worst loss is relative to the most accurate fixed depth per seed. Eligibility uses a two-point allowance with no separate BPB filter. Peak is PyTorch allocated memory, including the shared GPU base.",
        "",
        "| Arm | Parameters | Pass s | Updates s | Accuracy | BPB | Worst loss (pp) | Eligible | Peak GiB | vs 24 | vs fastest eligible fixed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in stats.items():
        out.append(
            f"| {k} | {v['params']:,} | {v['total']:.3f} | {v['updates']:.3f} | {100 * v['accuracy']:.3f}% | {v['bpb']:.5f} | {100 * v['worst']:+.3f} | {v['ok']}/{n} | {v['peak'] / 2**30:.2f} | {v['vs_full']:.3f}× | {v['vs_best']:.3f}× |"
        )
    out += [
        "",
        "![Curves and masks](long.svg)",
        "",
        "## Prespecified tests by seed",
        "",
        "The first rule requires at least 3× and no more than 2 percentage points of accuracy loss relative to full depth. The strict test compares accuracy with the most accurate fixed depth and time with the fastest eligible fixed depth. Negative loss means the candidate scored higher. The reference selected using each seed is an oracle comparator.",
        "",
        "| Seed | Candidate | Full / candidate | Loss vs full (pp) | 3× rule | Most accurate fixed | Loss vs best (pp) | Fastest eligible fixed | Fixed / candidate | Strict win |",
        "|---:|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for s, x in data.items():
        r = x["runs"]
        lead = max(t.FIXED, key=lambda j: r[j]["accuracy"])
        fastest = best(r)
        for k in ("grad", "prefix"):
            out.append(
                f"| {s} | {k} | {r['24']['total'] / r[k]['total']:.4f}× | {100 * (r['24']['accuracy'] - r[k]['accuracy']):+.3f} | {three(r, k)} | {lead} | {100 * drop(r, k):+.3f} | {fastest} | {r[fastest]['total'] / r[k]['total']:.4f}× | {win(r, k)} |"
            )
    out += [
        "",
        "## Time to the joint target",
        "",
        "Require at least 55% next-token accuracy and at most 1.65 bits per source byte on the same saved, reloaded and rescored checkpoint. Check every 1,536 updates (12,582,912 tokens). The first observed hit is an upper bound on the time of any unobserved earlier crossing. Misses have no time ratio. No extrapolation beyond the last point.",
        "",
        "| Seed | Earliest fixed hit | Fixed s | Full s | Grad s | Prefix s | Full / grad | Fixed / grad |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(x):
        return "Miss" if x is None else f"{x:.3f}"

    def ratio(x, y):
        return f"{x / y:.3f}×" if x and y else "—"

    for s, x in data.items():
        r = x["runs"]
        j = fastest_hit(r)
        tf = r[j]["target"] if j else None
        full, ag, ap = [r[k]["target"] for k in ("24", "grad", "prefix")]
        out.append(
            f"| {s} | {j or '—'} | {fmt(tf)} | {fmt(full)} | {fmt(ag)} | {fmt(ap)} | {ratio(full, ag)} | {ratio(tf, ag)} |"
        )
    out += [
        "",
        "## Does choosing blocks help?",
        "",
        "Deltas are gradient minus reference. Ratios are reference time divided by gradient time. Descriptive 95% Student intervals on log ratios use the three paired runs. These are small-sample estimates with no multiplicity correction. Each seed supplies one paired observation.",
        "",
        "| Reference | Median ratio | Geometric ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB | Grad faster |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("prefix", "best", *t.FIXED):
        pairs = [(r["grad"], r[best(r) if k == "best" else k]) for r in runs]
        ratios = [ref["total"] / v["total"] for v, ref in pairs]
        est, lo, hi = paired_interval(ratios)
        da = median(100 * (v["accuracy"] - ref["accuracy"]) for v, ref in pairs)
        db = median(v["bpb"] - ref["bpb"] for v, ref in pairs)
        out.append(
            f"| {k} | {median(ratios):.3f}× | {est:.3f} [{lo:.3f}, {hi:.3f}] | {da:+.3f} | {db:+.5f} | {sum(z > 1 for z in ratios)}/{n} |"
        )
    out += [
        "",
        "## Dataset",
        "",
        f"Each run uses 786,432 distinct training target windows and 1,024 development windows, with 128 target tokens each. The training targets decode to {first['meta'][3]:,} bytes and development to {first['meta'][4]:,} bytes. The sample contains equal C and C++ token counts and no padding or repeated target windows within a pass. Hash-based deduplication removed {first['meta'][8]:,} duplicate windows before sampling. Similar fragments may still occur. All seeds use the same windows.",
        "",
        "| Project | Training rows | Development rows |",
        "|---|---:|---:|",
    ]
    for name, tr, va in zip(
        ("FFmpeg", "PostgreSQL", "Godot", "Blender", "OpenCV", "PHP"),
        first["meta"][5],
        first["meta"][6],
        strict=True,
    ):
        out.append(f"| {name} | {tr:,} | {va:,} |")
    out += ["", "## All outcomes in run order"]
    for s, x in data.items():
        r = x["runs"]
        choices = [v["route"] for v in r["grad"]["curve"]]
        out += [
            "",
            f"### Seed {s}",
            "",
            f"[Log]({s}.log) · [Job]({s}.json) · {r['grad']['graphs'] - 1} different sparse routes · {sum(a != b for a, b in zip(choices, choices[1:]))} changes across 48 periods.",
            "",
            "| Arm | Pass s | BPB | Accuracy | Eligible | Verified hit s |",
            "|---|---:|---:|---:|---|---:|",
        ]
        for k, v in r.items():
            out.append(
                f"| {k} | {v['total']:.3f} | {v['bpb']:.6f} | {v['accuracy'] * 100:.3f}% | {ok(r, k)} | {fmt(v['target'])} |"
            )
    out += [
        "",
        f"Training service cost USD {sum(x['job']['cost'] for x in data.values()):.6f} before promotions. [Hardware screen and total charges](hardware.md). Shared data preparation and warm-up are excluded from pass clocks. This is a fixed budget on development data, with shared settings across compact and full variants. It does not establish convergence or the quality of generated programs.",
        "",
        "[Six-point sensitivity analysis](tolerance.md) · [Compute and selection](efficiency.md) · [Depth comparisons](depth.md) · [Protocol](../../tall_protocol.md) · [Training](../../tall_train.py) · [Every score](long.csv) · [Routing decisions](long-routes.csv)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    from gradient_report import csv_rows

    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--csv", choices=("curve", "routes"))
    args = ap.parse_args()
    data = read_all(args.root)
    if args.csv:
        csv_rows(data, args.csv)
    else:
        print(render(data))
