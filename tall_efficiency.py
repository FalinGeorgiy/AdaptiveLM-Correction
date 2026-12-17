"""Exploratory breakdown of clocks, depth selection and approximate compute."""

import sys
from collections import Counter
from pathlib import Path
from statistics import median

import tall_plan as t
from gradient_report import drop
from stream_report import require
from tall_report import read_all


def common(runs, tolerance):
    eligible = [
        k for k in t.FIXED if all(drop(r, k) <= tolerance + 1e-12 for r in runs)
    ]
    return min(
        eligible, key=lambda k: median(r[k]["total"] for r in runs), default=None
    )


def dominant_fixed(runs, candidate):
    return [
        k
        for k in t.FIXED
        if all(
            r[k]["total"] < r[candidate]["total"]
            and r[k]["accuracy"] > r[candidate]["accuracy"]
            and r[k]["bpb"] < r[candidate]["bpb"]
            for r in runs
        )
    ]


def work(counts):
    """Two analytic conventions for QK and AV, expressed in PFLOPs."""
    d = t.WIDTH
    n = 128
    return tuple(
        6
        * t.BATCH
        * n
        * (t.N * d * 4096 + sum(counts) * (12 * d**2 + edges * d))
        / 1e15
        for edges in (n + 1, 2 * n)
    )


def clocks(run):
    io = sum(v["elapsed"] - v["fit"] for v in run["curve"] if v["sha"])
    other = run["total"] - io - run["updates"]
    require(other > 0, "Inconsistent aggregate clock")
    return run["updates"], io, other


def routes(run):
    ids = [v["route"][1] + 1 for v in run["curve"]]
    selected = Counter(ids)
    top, count = selected.most_common(1)[0]
    sparse = [v - 896 for v in run["counts"][1:]]
    require(sum(sparse) == 11392 and min(sparse) >= 0, "Sparse counts")
    return (
        top,
        count,
        sparse[top - 2],
        sum(a != b for a, b in zip(ids, ids[1:])),
        len(selected),
    )


def transitions(r):
    grad = r["grad"]["curve"]
    prefix = r["prefix"]["curve"]
    for i in range(1, len(grad) - 1):
        a, b = grad[i - 1 : i + 1]
        p, q = prefix[i - 1 : i + 1]
        require(
            a["step"] == p["step"] and b["step"] == q["step"], "Unpaired measurements"
        )
        prev, nxt = a["route"][1], b["route"][1]
        change = 100 * (b["accuracy"] - a["accuracy"])
        baseline = 100 * (q["accuracy"] - p["accuracy"])
        gap = b["scores"][nxt] - b["scores"][prev]
        yield (
            prev != nxt,
            change,
            change - baseline,
            b["bpb"] - a["bpb"],
            b["step"],
            prev + 1,
            nxt + 1,
            gap,
        )


def switch_table(data):
    out = [
        "",
        "## Development changes around switches",
        "",
        "Compare consecutive scores after each period. The first period has no previous choice. The last period includes an extra 128 full updates. Both are excluded. This leaves 46 changes per seed. The paired difference subtracts the change in prefix accuracy over the same steps. Changes are measured in percentage points. The last columns describe the largest accuracy decline in each group and the score increase of the newly selected block over the previous block in that pulse.",
        "",
        "| Seed | Second block | Periods | Median Δ accuracy | Median Δ vs prefix | Median Δ BPB | Minimum Δ accuracy | End step | Blocks | Score gap |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for s, x in data.items():
        events = list(transitions(x["runs"]))
        for changed in (False, True):
            group = [a for a in events if a[0] == changed]
            label = "Switch" if changed else "Keep"
            if not group:
                out.append(f"| {s} | {label} | 0 | — | — | — | — | — | — | — |")
                continue
            da, diff, db = (median(a[i] for a in group) for i in (1, 2, 3))
            _, worst, _, _, step, i, j, gap = min(group, key=lambda a: a[1])
            out.append(
                f"| {s} | {label} | {len(group)} | {da:+.3f} | {diff:+.3f} | {db:+.4f} | {worst:+.3f} | {step:,} | {i} → {j} | {gap:.6f} |"
            )
    out += [
        "",
        "These adjacent changes are dependent, and the decision to switch depends on the state of training. Prefix follows a different trajectory. A causal comparison would branch from the same model, optimizer and data position after the same pulse and replay the next 240 updates with and without the switch.",
    ]
    return out


def render(data):
    runs = [x["runs"] for x in data.values()]
    out = [
        "# What the controller changed",
        "",
        "These exploratory diagnostics use the same paired runs. The [registered pass criteria](README.md) remain unchanged.",
        "",
        "## One fixed recipe across all three seeds",
        "",
        "For each tolerance, require one fixed depth to stay within the tolerance of the best fixed accuracy on every seed. Among eligible depths choose the one with the shortest median pass. This removes per-seed switching. It still selects on the observed development runs and needs fresh confirmation.",
        "",
        "| Allowed loss (pp) | Depth | Pass s | Worst loss (pp) | Median fixed / gradient |",
        "|---:|---:|---:|---:|---:|",
    ]
    for tol in (0, 0.005, 0.01, 0.015, t.DROP):
        k = common(runs, tol)
        if k is None:
            out.append(f"| {tol * 100:g} | None | — | — | — |")
        else:
            ratio = median(r[k]["total"] / r["grad"]["total"] for r in runs)
            worst = 100 * max(drop(r, k) for r in runs)
            elapsed = median(r[k]["total"] for r in runs)
            out.append(
                f"| {tol * 100:g} | {k} | {elapsed:.3f} | {worst:.3f} | {ratio:.3f}× |"
            )
    for candidate in ("grad", "prefix"):
        depths = ", ".join(dominant_fixed(runs, candidate)) or "none"
        out += [
            "",
            f"Fixed depths with shorter time, higher accuracy and lower BPB than **{candidate}** on every seed — {depths}.",
        ]
    out += [
        "",
        "## Choice of second block",
        "",
        "Block 1 is mandatory. The other block is chosen after each full pulse. Selection counts refer to periods. Exposure counts refer to actual sparse steps, since the last sparse interval is shorter. The logs record one score per block after each pulse. This association cannot establish why a block won or what another choice would have achieved.",
        "",
        "| Seed | Most selected block (one-based) | Periods out of 48 | Steps out of 11,392 | Distinct choices | Switches out of 47 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for s, x in data.items():
        top, n, steps, changes, unique = routes(x["runs"]["grad"])
        out.append(f"| {s} | {top} | {n} | {steps:,} | {unique} | {changes} |")
    out += switch_table(data)
    out += [
        "",
        "## Compute and time",
        "",
        "The training estimate uses F = 6 B L [N d V + H (12 d² + a d)] with B = 64 rows, L = 128 targets, N = 12,288 updates, width d = 320 and vocabulary V = 4,096. H sums the actual number of blocks used over all training steps. The first term covers the output projection. The block term covers attention and feed-forward projections plus two attention products. Use a = L + 1 for triangular attention and a = 2L for square attention. Six counts one forward and two backward matrix multiplies at two operations per multiply-add.",
        "",
        "These are analytical training estimates in units of 10¹⁵ operations. They omit lookups, normalization, activation, softmax, optimizer, routing and evaluation work. They are separate from hardware counters and billed time.",
        "",
        "| Arm | Mean active blocks | Triangular PFLOPs | Square PFLOPs | Update s | Export s | Other s | Pass s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in t.ARMS:
        counts = [r[k]["counts"] for r in runs]
        require(len(set(map(sum, counts))) == 1, "Different compute budgets")
        tri, square = work(counts[0])
        train, io, other = map(median, zip(*(clocks(r[k]) for r in runs), strict=True))
        total = median(r[k]["total"] for r in runs)
        out.append(
            f"| {k} | {sum(counts[0]) / t.N:.4f} | {tri:.3f} | {square:.3f} | {train:.3f} | {io:.3f} | {other:.3f} | {total:.3f} |"
        )
    out += [
        "",
        "Update time includes graph capture, switches and gradient selection. Export time includes AdamW checks, hashing, writing, clearing, reloading, bitwise comparison and rescoring. Other time includes setup and the 48 regular development evaluations. Each column uses its own median so the displayed components can differ slightly from the median total. All clocks omit the shared dataset build and disposable warm-up.",
        "",
        "[Depth crossovers](depth.md) · [Hardware charges](hardware.md) · [Recorded choices](long-routes.csv)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    print(render(read_all(Path(sys.argv[1]))))
