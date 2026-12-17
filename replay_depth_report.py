"""Audit each depth, decision, retained update and verification time offline."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import small_plan as p
from replay_report import SEEDS, check_job, hit_time, pair
from research import interval
from small_frontier import common, step_flops
from small_report import digest
from small_switch import decide
from stream_report import require

ARMS = (
    "graph",
    "staged",
    "auto",
    "late",
    "renew",
    "early",
    "fork",
    "four",
    "six",
    "eight",
)
NEXT = {4: 6, 6: 8, 8: 12}


def order(seed):
    return (ARMS, ARMS[::-1], ARMS[4:] + ARMS[:4])[SEEDS.index(seed)]


def probe(row, step, current, base):
    _, origin, d, chosen, total, kept, seconds, probes = row
    require(
        origin == step
        and d == current
        and chosen in (d, NEXT[d])
        and 0 < seconds < math.inf,
        "Wrong fork",
    )
    a, b = [probes["64"][str(k)] for k in (d, NEXT[d])]
    for k, r in zip((d, NEXT[d]), (a, b), strict=True):
        n = 64 * step_flops(d) // step_flops(k)
        require(
            r["updates"] == n
            and r["flops"] == n * step_flops(k)
            and 0 <= r["accuracy"] <= 1
            and 0 <= r["bpb"] < math.inf,
            "Probe work mismatch",
        )
    grow = (
        a["bpb"] - b["bpb"] >= p.MARGIN
        and b["bpb"] < base
        and b["accuracy"] >= a["accuracy"]
        and (base - b["bpb"]) * a["flops"] > (base - a["bpb"]) * b["flops"]
    )
    require(
        chosen == (NEXT[d] if grow else d)
        and kept == (b if grow else a)["updates"]
        and total == a["updates"] + b["updates"],
        "Probe selection mismatch",
    )
    return chosen, total - kept, seconds


def arm_record(records, arm, initial):
    require(records[0] == ["start", arm, initial], "Wrong initialization or order")
    _, name, final, total, counts, captures, losses, peak = records[-1]
    require(
        name == arm
        and digest(final)
        and final != initial
        and captures > 0
        and peak > 0
        and 0 < total < math.inf,
        "Invalid final state",
    )
    iterator = iter(records[1:-1])
    points = []
    last = 0.0
    hit = None
    discarded = 0
    overhead = 0.0
    expected = [0] * 12
    d = 4
    if arm not in ("auto", "fork"):
        require(not losses, "Unexpected controller scores")
    for step in range(p.CHECK, p.STEPS + 1, p.CHECK):
        before = step - p.CHECK
        if arm == "fork":
            if before in (2048, 3072, 4096) and d in NEXT:
                entry = next(iterator, None)
                require(entry and entry[0] == "probe", "Missing probe")
                d, waste, cost = probe(entry, before, d, points[-1]["bpb"])
                discarded += waste
                overhead += cost
        elif arm != "auto":
            d = p.active(arm, step)
        row = next(iterator, None)
        require(
            row and row[:4] == ["point", arm, step, d],
            "Wrong depth or missing measurement",
        )
        _, _, _, _, loss, accuracy, elapsed, ready = row
        require(
            0 <= accuracy <= 1 and 0 <= loss < math.inf and last < elapsed < total,
            "Invalid metric",
        )
        expected[:d] = [v + p.CHECK for v in expected[:d]]
        point = dict(step=step, bpb=loss, accuracy=accuracy, elapsed=elapsed, depth=d)
        if hit is None and (d == 12 or arm in p.DEPTHS) and p.reached(point):
            require(
                ready and last < ready[0] <= elapsed and digest(ready[1]),
                "Missing verified target",
            )
            hit = dict(ready=ready[0], step=step, checkpoint=ready[1])
        else:
            require(ready is None, "Spurious target")
        points.append(point)
        last = elapsed
        if arm == "auto" and d == 4:
            if decide("auto", step, losses[: step // p.CHECK]):
                d = 12
    if arm == "auto":
        require(
            len(losses) == sum(r["depth"] == 4 for r in points),
            "Wrong number of signal checks",
        )
    else:
        require(not losses, "Wrong signal arm")
    require(
        next(iterator, None) is None and counts == expected and overhead < total,
        "Unaccounted work",
    )
    changes = [
        (v["step"] - p.CHECK, v["depth"])
        for u, v in zip(points, points[1:])
        if u["depth"] != v["depth"]
    ]
    return dict(
        curve=points,
        hit=hit,
        weights=final,
        total=total,
        peak=peak,
        captures=captures,
        changes=changes,
        discarded=discarded,
        probes=overhead,
    )


def depth_set(root, seed):
    baseline = pair(root, seed)
    stem = f"depth-{seed}"
    lines = (root / f"{stem}.log").read_text().strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Incomplete depth job"
    )
    rows = [json.loads(line[2:]) for line in lines if line.startswith("R ")]
    head = rows.pop(0)
    require(
        head
        == [
            "seed",
            seed,
            baseline["info"]["order"],
            *[baseline["cfg"][k] for k in ("gpu", "torch", "cuda", "numpy")],
        ],
        "Seed or stream mismatch",
    )
    runs = {}
    for arm in order(seed):
        end = next((i for i, r in enumerate(rows) if r[0] == "end"), None)
        require(end is not None, "Missing arm")
        runs[arm] = arm_record(rows[: end + 1], arm, baseline["graph"]["initial"])
        rows = rows[end + 1 :]
    require(not rows, "Unexpected extra arms")
    return (
        runs,
        check_job(root, stem),
        baseline["graph"]["end"]["final"] == runs["graph"]["weights"],
    )


def uncertainty(trials):
    """Treat whole paired training runs as independent units."""

    def bounds(values, log=False):
        result = interval(values, log)
        return (
            f"{result['estimate']:.3f} [{result['t_low']:.3f}, {result['t_high']:.3f}]"
        )

    out = [
        "",
        "## Paired differences from full depth",
        "",
        "Mean difference across paired seeds with descriptive 95% Student intervals. Time ratios are geometric means on the log scale. Positive BPB or negative accuracy differences indicate worse quality. Three pairs give unstable intervals and these nine exploratory contrasts have no multiplicity correction.",
        "",
        "| Candidate | Pass ratio | Δ BPB | Δ accuracy (pp) | Peak allocated MiB, median |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS[1:]:
        pairs = [(r["graph"], r[arm]) for r, _, _ in trials.values()]
        ratios = [math.log(a["total"] / b["total"]) for a, b in pairs]

        def delta(name, scale=1):
            return bounds(
                [
                    scale * (b["curve"][-1][name] - a["curve"][-1][name])
                    for a, b in pairs
                ]
            )

        memory = median(b["peak"] for _, b in pairs) / 2**20
        out.append(
            f"| {arm} | {bounds(ratios, True)} | {delta('bpb')} | {delta('accuracy', 100)} | {memory:.1f} |"
        )
    return out


def fixed_curves(runs):
    return {
        p.DEPTHS[a]: dict(
            curve=[
                dict(r, flops=r["step"] * step_flops(p.DEPTHS[a]))
                for r in runs[a]["curve"]
            ]
        )
        for a in ("four", "six", "eight", "graph")
    }


def fixed_frontier(trials):
    out = [
        "",
        "## Fixed depth at equal budgets",
        "",
        "Last shared observation budget per seed and axis. Select the lowest BPB among the latest available checks at or before that budget. Use all four fixed prefixes and no interpolation. The FLOP estimate includes dense training work only. This exploratory comparison excludes final I/O and cannot identify the best time to grow.",
        "",
        "| Seed | Budget | Best depth | Update | BPB | Accuracy |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for seed, (runs, _, _) in trials.items():
        fixed = fixed_curves(runs)
        for axis in ("step", "elapsed", "flops"):
            budget, depth, choices = list(common(fixed, axis))[-1]
            point = choices[depth]
            unit = dict(
                step=f"{budget:,} updates",
                elapsed=f"{budget:.3f} s",
                flops=f"{budget / 1e12:.3f} TFLOP",
            )[axis]
            out.append(
                f"| {seed} | {unit} | {depth} | {point['step']:,} | {point['bpb']:.6f} | {100 * point['accuracy']:.3f}% |"
            )
    return out


def fixed_contrasts(trials):
    out = [
        "",
        "## When does full depth lead?",
        "",
        "Exploratory diagnostic. Find the first update after which the full model always leads the prefix by at least 0.005 BPB with no lower accuracy at equal updates, including that first check. Require three or more consecutive checks through the end. Then compare full minus prefix at the end of their shared clock and work ranges. Positive BPB and negative accuracy differences favor the prefix.",
        "",
        "| Seed | Prefix | Start of sustained lead at equal steps | Full steps at clock limit | Δ BPB (time) | Δ pp (time) | Full steps at work limit | Δ BPB (work) | Δ pp (work) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, (runs, _, _) in trials.items():
        fixed = fixed_curves(runs)
        for depth in (4, 6, 8):
            lead = []
            for a, b in zip(fixed[12]["curve"], fixed[depth]["curve"], strict=True):
                if a["bpb"] + p.MARGIN <= b["bpb"] and a["accuracy"] >= b["accuracy"]:
                    lead.append(a["step"])
                else:
                    lead.clear()
            first = f"{lead[0]:,}" if len(lead) >= 3 else "none"
            parts = [str(seed), str(depth), first]
            for axis in ("elapsed", "flops"):
                _, _, r = list(common({k: fixed[k] for k in (depth, 12)}, axis))[-1]
                parts.extend(
                    [
                        f"{r[12]['step']:,}",
                        f"{r[12]['bpb'] - r[depth]['bpb']:+.5f}",
                        f"{100 * (r[12]['accuracy'] - r[depth]['accuracy']):+.3f}",
                    ]
                )
            out.append("| " + " | ".join(parts) + " |")
    out.extend(
        [
            "",
            "The prefix reaches 6,144 updates at both pairwise limits. Check spacing is 256 updates, so the latest eligible full-depth point can leave unused time or work. These are independent trajectories. A lasting gap at matched steps does not predict the payoff from activating new blocks in a trained prefix.",
        ]
    )
    return out


def report(trials):
    out = [
        "# CUDA graph depth comparison",
        "",
        "Each seed uses one GPU allocation for the ten schedules. The comparator is full depth with graph replay on the same allocation. Time covers setup, capture, probes, target checks, checkpoint writing and reload. Accuracy and BPB use development data. The joint target requires at most 1.65 BPB and at least 69% accuracy at the same check. Lower BPB is better.",
        "",
        "| Schedule | Median pass s | Median pass ratio | Median BPB | Median accuracy | Joint hits | Paired target wins | Endpoint parity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    n = len(trials)
    for arm in ARMS:
        pairs = [(runs["graph"], runs[arm]) for runs, _, _ in trials.values()]
        ratios = [r["total"] / v["total"] for r, v in pairs]
        times = [v["total"] for r, v in pairs]
        bpb = [v["curve"][-1]["bpb"] for r, v in pairs]
        acc = [v["curve"][-1]["accuracy"] for r, v in pairs]
        hits = sum(bool(v["hit"]) for r, v in pairs)
        comparable = [(r["hit"], v["hit"]) for r, v in pairs if r["hit"] and v["hit"]]
        wins = sum(a["ready"] > b["ready"] for a, b in comparable)
        parity = sum(
            v["curve"][-1]["bpb"] <= r["curve"][-1]["bpb"]
            and v["curve"][-1]["accuracy"] >= r["curve"][-1]["accuracy"]
            for r, v in pairs
        )
        win = f"{wins}/{len(comparable)}" if comparable and arm != "graph" else "—"
        out.append(
            f"| {arm} | {median(times):.3f} | {median(ratios):.3f}× | {median(bpb):.6f} | {100 * median(acc):.3f}% | {hits}/{n} | {win} | {parity}/{n} |"
        )
    out.extend(
        [
            "",
            "Ratios divide full graph time by candidate time within a seed. Shorter passes with misses are not improvements in time to target. A paired win requires both models to reach the joint target. Endpoint parity separately requires no higher BPB and no lower accuracy. Hits for an expanding method require all twelve blocks. A controller that stays shallow is a shallow result.",
            "",
            "![Pass times and target outcomes](depth.svg)",
            *uncertainty(trials),
            *fixed_frontier(trials),
            *fixed_contrasts(trials),
            "",
            "## Seed-level measurements",
        ]
    )
    for seed, (runs, job, matched) in trials.items():
        out.extend(
            [
                "",
                f"### Seed {seed}",
                "",
                f"Control final hash matches the separate replay job: {matched}. [Measurements](depth-{seed}.log) · [Job](depth-{seed}.json)",
                "",
                "| Arm in run order | Active blocks | Final BPB | Accuracy | Pass s | Verified target s | Discarded steps | Probe s |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, r in runs.items():
            first = r["curve"][0]["depth"]
            path = str(first) + "".join(
                f" → {d} after {step:,}" for step, d in r["changes"]
            )
            last = r["curve"][-1]
            out.append(
                f"| {arm} | {path} | {last['bpb']:.6f} | {100 * last['accuracy']:.3f}% | {r['total']:.3f} | {hit_time(r)} | {r['discarded']} | {r['probes']:.3f} |"
            )
    out.extend(
        [
            "",
            f"API-attributed cost for the depth jobs USD {sum(job['cost'] for _, job, _ in trials.values()):.6f} before promotions. The execution pairs are reported separately.",
            "",
            "No held-out testing or independent tuning. The fork uses the development signal to select branches. A comparison on fresh projects is needed to evaluate generalization. [Design](../../replay_depth.md) · [Full-depth execution pairs](README.md)",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    print(report({seed: depth_set(root, seed) for seed in SEEDS}))
