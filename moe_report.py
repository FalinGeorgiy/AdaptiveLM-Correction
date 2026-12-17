"""Rebuild the four-pair small MoE study and audit routed-token accounting."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

import moe_schedule as m
import selective_plan as p
from replay_report import check_job, paired_interval
from small_report import digest
from stream_report import require


def verify_stats(name, stats):
    if name.startswith("D"):
        require(stats == [], "Unexpected routing")
        return
    require(len(stats) == 12, "Missing block")
    for count, (loads, moment) in zip(
        p.counts(name[1:], m.N)[1:-1], stats, strict=True
    ):
        require(
            len(loads) == 4
            and all(type(v) is int and v >= 0 for v in loads)
            and sum(loads) == count * m.BATCH * 128,
            "Missing or excess tokens",
        )
        require(
            0 <= moment < math.inf and (moment > 0) == (count > 0),
            "Router moment missing or unexpected",
        )


def arm(records, name):
    tag, k, initial = next(records)
    require((tag, k) == ("start", name) and digest(initial), "Invalid start")
    curve = []
    last = 0
    for step in range(m.CHECK, m.N + 1, m.CHECK):
        tag, k, i, bpb, acc, t = next(records)
        require(
            (tag, k, i) == ("point", name, step)
            and 0 <= bpb < math.inf
            and 0 <= acc <= 1
            and last < t < math.inf,
            "Wrong score or order",
        )
        last = t
        curve.append(dict(step=i, bpb=bpb, accuracy=acc, elapsed=t))
    tag, k, sha, total, peak, caps, stats = next(records)
    require(
        (tag, k) == ("end", name)
        and digest(sha)
        and sha != initial
        and last < total < math.inf
        and 0 < peak <= 48 * 2**30
        and caps == 1 + int(name.endswith("every8")),
        "Invalid checkpoint or graph count",
    )
    verify_stats(name, stats)
    return dict(
        initial=initial,
        sha=sha,
        curve=curve,
        total=total,
        bpb=bpb,
        accuracy=acc,
        peak=peak,
        stats=stats,
    )


def parse(text):
    lines = text.strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Incomplete study"
    )
    rows = (json.loads(line[2:]) for line in lines if line.startswith("M "))
    streams = set()
    initial = set()
    final = set()
    data = {}
    for s in m.SEEDS:
        tag, seed, stream, gpu, version, sizes = next(rows)
        require(
            (tag, seed, gpu, version)
            == ("config", s, "NVIDIA RTX A6000", "2.6.0+cu124")
            and digest(stream)
            and stream not in streams
            and sizes == [m.size(k)[0] for k in ("D12", "M12")],
            "Wrong seed, device, stream or size",
        )
        streams.add(stream)
        r = {k: arm(rows, k) for k in m.order(s)}
        for family in ("M", "D"):
            starts = {v["initial"] for k, v in r.items() if k.startswith(family)}
            require(
                len(starts) == 1 and starts.isdisjoint(initial),
                "Unpaired initialization",
            )
            initial.update(starts)
        final.update(v["sha"] for v in r.values())
        data[s] = r
    require(
        next(rows, None) is None and len(final) == len(m.ARMS) * len(m.SEEDS),
        "Extra records or duplicate checkpoints",
    )
    return data


def read(root):
    job = check_job(root, "mixture")
    require(job["name"] == "adaptive-mixture-mask-64", "Unexpected run")
    failed = 0
    for stem in ("capture-failure", "capture-static-failure"):
        fail = json.loads((root / (stem + ".json")).read_text())
        text = (root / (stem + ".log")).read_text()
        require(
            fail["state"] == "failed"
            and fail["exit"] != 0
            and 0 <= fail["cost"] <= 0.15
            and "operation not permitted when stream is capturing" in text
            and 'M ["start"' not in text,
            "Missing warm-up failure",
        )
        failed += fail["cost"]
    return parse((root / "mixture.log").read_text()), job["cost"], failed


def drop(r, k):
    return max(r[j]["accuracy"] for j in m.FIXED) - r[k]["accuracy"]


def ok(r, k):
    return drop(r, k) <= p.DROP + 1e-12


def best(r):
    return min((k for k in m.FIXED if ok(r, k)), key=lambda k: r[k]["total"])


def wins(r, k="Mevery8"):
    return ok(r, k) and r[k]["total"] < min(
        r[best(r)]["total"], r[k[0] + "12"]["total"]
    )


def summary(data):
    out = {}
    for k in sorted(
        m.ARMS, key=lambda k: (k[0], k.endswith("every8"), p.evaluation_depth(k[1:]))
    ):
        runs = list(data.values())
        out[k] = {
            v: median(r[k][v] for r in runs)
            for v in ("accuracy", "total", "peak", "bpb")
        }
        out[k].update(
            worst=max(drop(r, k) for r in runs),
            ok=sum(ok(r, k) for r in runs),
            vs_full=median(r[k[0] + "12"]["total"] / r[k]["total"] for r in runs),
            vs_best=median(r[best(r)]["total"] / r[k]["total"] for r in runs),
        )
    return out


def loads(data):
    for seed, r in data.items():
        for k, v in r.items():
            for i, (counts, norm) in enumerate(v["stats"], 1):
                if sum(counts):
                    yield [
                        seed,
                        k,
                        i,
                        *counts,
                        sum(counts),
                        max(counts) / sum(counts),
                        norm,
                    ]


def write_csv(data, mode):
    w = csv.writer(sys.stdout, lineterminator="\n")
    if mode == "loads":
        w.writerow(
            [
                "seed",
                "arm",
                "block",
                "e0",
                "e1",
                "e2",
                "e3",
                "assigned",
                "largest_fraction",
                "router_first_moment_norm",
            ]
        )
        w.writerows(loads(data))
    else:
        w.writerow(["seed", "arm", "step", "bpb", "accuracy", "elapsed_seconds"])
        for s, r in data.items():
            for k, v in r.items():
                for x in v["curve"]:
                    w.writerow([s, k, x["step"], x["bpb"], x["accuracy"], x["elapsed"]])


def render(data, cost, failed):
    stats = summary(data)
    runs = list(data.values())
    result = sum(wins(r) for r in runs)
    out = [
        "# Shared plus routed experts at small scale",
        "",
        f"**Primary successes {result}/{len(runs)}.** Each seed must meet the accuracy floor and beat both fixed MoE-12 and the fastest eligible fixed model. A positive overall outcome requires all four.",
        "",
        "D denotes a dense feed-forward network. M denotes one shared expert and one of four routed experts per token. Numbers denote fixed depth. The every8 variants train all twelve layers once every eight updates and four otherwise. They evaluate all twelve. The floor is the best fixed next-byte accuracy on each seed minus 2 percentage points. BPB is reported separately.",
        "",
        "Four paired seeds, reversed and rotated order, one RTX A6000, deterministic CUDA Graphs, BF16, AdamW, 768 updates and 1,572,864 C/C++ byte targets per arm. Each arm uses the same stream per seed. The initialization hash must match within each family. Median pass times include model transfer, capture, routing, switching, development evaluation, checkpoint save, reload and rescoring. Shared startup, CPU setup and warm-up are excluded.",
        "",
        "| Arm | Resident | Active at evaluation | Time s | BPB | Accuracy | Worst loss (pp) | Within 2 pp | Peak MiB | vs own 12 | vs fastest eligible fixed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in stats.items():
        total, active = m.size(k)
        out.append(
            f"| {k} | {total:,} | {active:,} | {v['total']:.3f} | {v['bpb']:.5f} | {100 * v['accuracy']:.3f}% | {100 * v['worst']:.3f} | {v['ok']}/4 | {v['peak'] / 2**20:.1f} | {v['vs_full']:.3f}× | {v['vs_best']:.3f}× |"
        )
    out += [
        "",
        f"Times, scores and peak allocations before export are medians. Ratios are medians of paired reference time divided by candidate time. Values above one mean a shorter pass. Active counts include the full embedding, output and one selected routed expert per block. On the four-layer updates D uses {m.size('D4')[1]:,} parameters per token and M uses {m.size('M4')[1]:,}. All resident layers are saved. Different tokens can update different experts in the same batch.",
        "",
        "![Verified pass by seed](mixture.svg)",
        "",
        "## Paired comparisons",
        "",
        "Differences are candidate minus reference. Ratios are geometric means with descriptive 95% Student intervals on log ratios across seeds. Four seeds in a single allocation cannot characterize variation across devices or datasets. Intervals are unstable and unadjusted for multiple comparisons.",
        "",
        "| Candidate | Reference | Verified time ratio [95% interval] | Median Δ accuracy (pp) | Median Δ BPB |",
        "|---|---|---:|---:|---:|",
    ]
    for k, j in [
        ("Mevery8", "M12"),
        ("Mevery8", "best"),
        ("Mevery8", "M5"),
        ("Mevery8", "M6"),
        ("Mevery8", "D5"),
        ("Mevery8", "D6"),
        ("Mevery8", "Devery8"),
        ("M12", "D12"),
        ("Devery8", "D12"),
        ("Devery8", "best"),
    ]:
        pairs = [(r[k], r[best(r) if j == "best" else j]) for r in runs]
        ratio, lo, hi = paired_interval([b["total"] / a["total"] for a, b in pairs])
        da = median(100 * (a["accuracy"] - b["accuracy"]) for a, b in pairs)
        db = median(a["bpb"] - b["bpb"] for a, b in pairs)
        out.append(
            f"| {k} | {j} | {ratio:.3f} [{lo:.3f}, {hi:.3f}] | {da:+.3f} | {db:+.5f} |"
        )
    out += [
        "",
        "The cross-family ratios include tile padding, packing, routing, logging and parameter differences. They do not isolate router time. Only final checkpoints were exported. The curves cannot verify time to a common quality or long-run pretraining speed.",
        "",
        "## Per-seed hybrid decisions",
        "",
        "| Seed | Floor | Fastest eligible fixed | Δ accuracy vs M12 (pp) | M12 / hybrid | Fastest / hybrid | Qualifies | Wins |",
        "|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for seed, r in data.items():
        k = "Mevery8"
        ref = best(r)
        a, b = r[k], r["M12"]
        floor = 100 * (max(r[j]["accuracy"] for j in m.FIXED) - p.DROP)
        out.append(
            f"| {seed} | {floor:.3f}% | {ref} | {100 * (a['accuracy'] - b['accuracy']):+.3f} | {b['total'] / a['total']:.3f}× | {r[ref]['total'] / a['total']:.3f}× | {ok(r, k)} | {wins(r)} |"
        )
    out += [
        "",
        "## Token audit",
        "",
        "Each token selects one expert. Stable packing leaves four extra tiles of 32 rows per block per update. These process padding or unused capacity with no dropped tokens. For each active block the four logged counts must sum to updates × 2,048 and the final router AdamW first moment must be nonzero. The [reference test](../../test_stream.py) also compares outputs and gradients against direct per-token evaluation. The counters alone cannot prove a one-to-one mapping.",
        "",
        "| Arm | Assigned across blocks and seeds | Largest share, median | Largest share, max | Zero-load experts | Min router moment norm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in stats:
        if not k.startswith("M"):
            continue
        rows = [x for x in loads(data) if x[1] == k]
        out.append(
            f"| {k} | {sum(x[-3] for x in rows):,} | {100 * median(x[-2] for x in rows):.2f}% | {100 * max(x[-2] for x in rows):.2f}% | {sum(x[3:7].count(0) for x in rows)} | {min(x[-1] for x in rows):.4g} |"
        )
    out += [
        "",
        "## All endpoints in execution order",
        "",
        "| Seed | Arm | Seconds | BPB | Accuracy | Loss (pp) | Peak MiB |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for seed, r in data.items():
        for k, v in r.items():
            out.append(
                f"| {seed} | {k} | {v['total']:.3f} | {v['bpb']:.5f} | {100 * v['accuracy']:.3f}% | {100 * drop(r, k):.3f} | {v['peak'] / 2**20:.1f} |"
            )
    out += [
        "",
        f"Provider cost USD {cost:.6f} for the scored run plus USD {failed:.6f} for failed warm-ups before promotions. [First failure](capture-failure.log) · [Second failure](capture-static-failure.log) · [Protocol and changes](../../moe_protocol.md)",
        "",
        "[Job](mixture.json) · [Raw log](mixture.log) · [All checks](mixture.csv) · [Block loads](loads.csv) · [Training](../../moe_train.py)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--csv", choices=["loads", "curve"])
    args = ap.parse_args()
    data, cost, failed = read(args.root)
    if args.csv:
        write_csv(data, args.csv)
    else:
        print(render(data, cost, failed))
