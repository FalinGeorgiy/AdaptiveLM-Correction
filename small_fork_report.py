"""Recompute the branch choices and costs without a training installation."""

import argparse
import json
import math
from pathlib import Path

import small_plan as p
from small_frontier import load, step_flops
from small_report import HASHES, digest
from stream_report import require


def valid(r):
    return 0 <= r["accuracy"] <= 1 and 0 <= r["bpb"] < math.inf


def audit_forks(text, initial):
    lines = text.strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Missing completion"
    )
    rows = [json.loads(line[6:]) for line in lines if line.startswith("SMALL ")]
    require(
        [r["kind"] for r in rows] == ["origin", "fork", "fork", "fork", "done"],
        "Missing fork",
    )
    head, *forks, end = rows
    require(
        head["initial"] == initial
        and head["hashes"] == HASHES
        and head["seed"] == p.SEED,
        "Mismatched inputs",
    )
    for row, (start, depth, next_depth) in zip(
        forks, [(2048, 4, 6), (3072, 6, 8), (4096, 8, 12)], strict=True
    ):
        require(
            (row["step"], row["depth"]) == (start, depth)
            and row["reverse"] == (depth == 6)
            and digest(row["origin"])
            and valid(row["base"])
            and not row["online"]
            and row["retained"] == 0
            and set(row["probes"]) == set(row["choices"]) == {"64", "512"},
            "Invalid origin",
        )
        for horizon in (64, 512):
            trial = row["probes"][str(horizon)]
            require(
                set(trial) == {str(depth), str(next_depth)}, "Wrong depth comparison"
            )
            for d in (depth, next_depth):
                item = trial[str(d)]
                n = horizon * step_flops(depth) // step_flops(d)
                require(
                    item["updates"] == n
                    and item["flops"] == n * step_flops(d)
                    and valid(item)
                    and 0 < item["seconds"] < row["total"] < math.inf,
                    "Invalid work",
                )
            a, b = trial[str(depth)], trial[str(next_depth)]
            gain = row["base"]["bpb"]
            better = (
                a["bpb"] - b["bpb"] >= p.MARGIN
                and b["accuracy"] >= a["accuracy"]
                and gain > b["bpb"]
                and (gain - b["bpb"]) * a["flops"] > (gain - a["bpb"]) * b["flops"]
            )
            require(row["choices"][str(horizon)] is better, "Invalid depth decision")
        long = row["probes"]["512"]
        require(
            row["executed"] == sum(v["updates"] for v in long.values())
            and row["total"] >= sum(v["seconds"] for v in long.values()),
            "Unaccounted probe",
        )
    require(sum(r["total"] for r in forks) <= end["seconds"] < math.inf, "Invalid time")
    return forks, end["seconds"]


def report(forks, seconds):
    out = [
        "# Depth probes from the same training state",
        "",
        "| Origin step | Blocks | Stay / grow updates | BPB stay | BPB grow | Grow − stay accuracy (pp) | Decision |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in forks:
        for h in ("64", "512"):
            a, b = sorted(map(int, row["probes"][h]))
            left, right = [row["probes"][h][str(d)] for d in (a, b)]
            action = "grow" if row["choices"][h] else "stay"
            out.append(
                f"| {row['step']:,} | {a} → {b} | {h} / {right['updates']} | {left['bpb']:.6f} | {right['bpb']:.6f} | {100 * (right['accuracy'] - left['accuracy']):+.3f} | {action} |"
            )
    agree = sum(r["choices"]["64"] == r["choices"]["512"] for r in forks)
    cost = sum(r["total"] for r in forks)
    count = sum(r["executed"] for r in forks)
    out.extend(
        [
            "",
            f"The short and long choices agreed at {agree} of 3 related origins. Probe time was {cost:.3f} s including all {count:,} discarded updates and restoration. The prescribed path and diagnostics took {seconds:.3f} s together after data preparation.",
            "",
            "The short path is a prefix of each longer probe. Update budgets differ because the deeper step costs more. A decision to stay means the larger branch did not satisfy all three requirements for BPB, accuracy and gain per estimated training FLOP.",
            "",
            "No independent seeds, no held-out test and no measured online speedup. Agreement alone is uninformative if all decisions are identical. These observations cannot rule out a later payoff.",
            "",
            "[Protocol](../../small_forks.md) · [Raw log](forks.log) · [Job](forks.json)",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    print(
        report(*audit_forks((root / "forks.log").read_text(), load(root)[4]["initial"]))
    )
