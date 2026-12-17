"""Descriptive crossover checks at equal steps and on supported clock intervals."""

import sys
from pathlib import Path

import tall_plan as t
from tall_report import read_all


def dominates(a, b):
    return a["accuracy"] > b["accuracy"] and a["bpb"] < b["bpb"]


def comparisons(runs, a, b):
    pairs = []
    for r in runs:
        left = r[a]["curve"]
        right = r[b]["curve"]
        pairs.append(
            [(x, y) for x, y in zip(left, right, strict=True) if x["sha"] and y["sha"]]
        )
    if not all(len(pair) == 8 for pair in pairs):
        raise ValueError("Missing exports")
    counts = []
    clock = []
    for checks in zip(*pairs, strict=True):
        counts.append(sum(dominates(x, y) for x, y in checks))
    for pair in pairs:
        end = min(pair[-1][0]["elapsed"], pair[-1][1]["elapsed"])
        obs = [[p[i] for p in pair if p[i]["elapsed"] <= end] for i in (0, 1)]
        if not all(obs):
            continue
        clock.append(dominates(obs[0][-1], obs[1][-1]))
    first = next((i + 1 for i, c in enumerate(counts) if c == len(pairs)), None)
    lasting = next(
        (i + 1 for i in range(len(counts)) if all(c == len(pairs) for c in counts[i:])),
        None,
    )
    return counts, first, lasting, clock


def render(data):
    runs = [v["runs"] for v in data.values()]
    out = [
        "# When does a deeper network help?",
        "",
        "Each count is the number of paired seeds on which the left arm has both higher next-token accuracy and lower BPB than the right at equal exposure. For example, 3 requires all three seeds. Columns correspond to the eight exported checkpoints. Count differences within each seed, never across unpaired runs.",
        "",
        "First all is the first checkpoint at which all seeds lead. Through end gives the first checkpoint from which every remaining check leads on every seed. An advantage that starts on the last check has no follow-up. Neither column implies what happens beyond this budget.",
        "",
        "| Left | Right | 12.6M | 25.2M | 37.7M | 50.3M | 62.9M | 75.5M | 88.1M | 100.7M | First all | Through end | Shared clock |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, b in [
        *zip(t.FIXED[1:], t.FIXED[:-1]),
        *[("24", k) for k in t.FIXED[:-2]],
        *[("grad", k) for k in (*t.FIXED, "prefix")],
    ]:
        counts, first, lasting, clock = comparisons(runs, a, b)

        def fmt(i):
            return f"{i * t.SAVE * t.BATCH * 128 / 1e6:.1f}M" if i else "—"

        out.append(
            f"| {a} | {b} | "
            + " | ".join(map(str, counts))
            + f" | {fmt(first)} | {fmt(lasting)} | {sum(clock)}/{len(clock)} |"
        )
    out += [
        "",
        "The shared-clock column uses the earlier final export within a pair as a deadline, then evaluates the latest verified checkpoint of each method available at that time. The denominator counts seeds with a measured checkpoint for both sides. A 0/0 means no overlap. The grid is coarse. These comparisons are exploratory and do not determine the registered accuracy allowance, time-to-target result or an optimal switching step.",
        "",
        "[Primary comparisons](README.md) · [Measurements](long.csv)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    print(render(read_all(Path(sys.argv[1]))))
