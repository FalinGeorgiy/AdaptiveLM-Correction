"""Cross-check growth against the fixed prefixes, with target misses left censored."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import small_plan as p
from small_fork_report import audit_forks
from small_frontier import load, step_flops
from small_report import audit, digest
from stream_report import require


def read(root):
    controls = load(root)
    cfg, _, growth = audit((root / "growth.log").read_text(), p.GROWTH)
    baseline = audit((root / "run.log").read_text())[0]
    require(
        cfg == baseline and controls[4]["initial"] == growth[0]["initial"],
        "Different environment or start",
    )
    audit_forks((root / "forks.log").read_text(), growth[0]["initial"])
    for run in growth:
        work = 0
        for row in run["curve"]:
            work += p.CHECK * step_flops(row["depth"])
            row["flops"] = work
    return controls, dict(zip(p.GROWTH, growth, strict=True))


def charges(root):
    cost = elapsed = 0
    for name in ("job", "middle", "forks", "growth"):
        job = json.loads((root / (name + ".json")).read_bytes())
        require(
            job["state"] == "succeeded"
            and job["exit"] == 0
            and job["gpu"] == "rtx_a6000"
            and digest(job["digest"]),
            "Unverified job",
        )
        seconds = (
            datetime.fromisoformat(job["finished"])
            - datetime.fromisoformat(job["started"])
        ).total_seconds()
        require(
            0 < seconds <= job["timeout"] and 0 <= job["cost"] <= 0.15, "Invalid bill"
        )
        elapsed += seconds
        cost += job["cost"]
    return elapsed, cost


def compare(controls, growth):
    full = controls[p.DEPTH]
    candidates = [r["hit"]["ready"] for r in controls.values() if r["hit"]]
    fastest = min(candidates, default=None)
    out = [
        "# Growth through the end of one pass",
        "",
        "One development seed. Identical starts and stream hashes. Verified target time requires both BPB ≤ 1.65 and accuracy ≥ 69% at the same check. Growth must reach full depth. Timers include transfer checks, file writing, reload and rescoring.",
        "",
        "| Schedule | Final BPB | Accuracy | Pass (s) | Estimated training TFLOP | Target (s) | Speed vs full | Speed vs fastest fixed hit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in [("Four", controls[4]), ("Full", full), *growth.items()]:
        last = r["curve"][-1]
        hit = r["hit"]
        label = f"{hit['ready']:.3f}" if hit else "miss"
        speed = best = "—"
        if name in growth and hit:
            if full["hit"]:
                speed = f"{full['hit']['ready'] / hit['ready']:.3f}×"
            if fastest:
                best = f"{fastest / hit['ready']:.3f}×"
        out.append(
            f"| {name} | {last['bpb']:.6f} | {100 * last['accuracy']:.3f}% | {r['end']['total']:.3f} | {last['flops'] / 1e12:.3f} | {label} | {speed} | {best} |"
        )
    out.extend(
        [
            "",
            "The staged run used 4 → 6 → 8 → 12 blocks. Late used 4 → 12. Estimates count forward and backward matrix products in training, without evaluation or optimizer operations. A faster pass with a missed target does not count as a speedup.",
            "",
            "## Changes versus full depth at 6,144 updates",
            "",
        ]
    )
    for name, r in growth.items():
        ref = full["curve"][-1]
        end = r["curve"][-1]
        db = end["bpb"] - ref["bpb"]
        da = (end["accuracy"] - ref["accuracy"]) * 100
        label = "met" if db <= 0 and da >= 0 else "missed"
        out.append(
            f"- {name.capitalize()} {label} endpoint parity. BPB change {db:+.6f}, accuracy change {da:+.3f} percentage points."
        )
    out.extend(
        [
            "",
            "## Shared-prefix timing check",
            "",
            "| Schedule | Time at step 2,048 (s) | BPB | Accuracy |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, r in [("Four", controls[4]), *growth.items()]:
        row = next(v for v in r["curve"] if v["step"] == 2048)
        out.append(
            f"| {name} | {row['elapsed']:.3f} | {row['bpb']:.6f} | {100 * row['accuracy']:.3f}% |"
        )
    out.extend(
        [
            "",
            "The same four-block prefix was trained in different positions and allocations. Hardware load and kernel behavior can affect time. No correction for timing drift is applied. These measurements do not establish noninferiority or population speedup. The held-out test is still sealed.",
        ]
    )
    out.extend(
        [
            "",
            "## How much of the global learning-rate schedule remains?",
            "",
            "| Schedule | Newly enabled blocks | Step of first update | Updates remaining | Share of summed base rates |",
            "|---|---|---:|---:|---:|",
        ]
    )
    mass = sum(map(p.rate, range(1, p.STEPS + 1)))
    for arm in p.GROWTH:
        plan = p.SCHEDULES[arm]
        for (_, prev), (i, depth) in zip(plan, plan[1:]):
            fraction = sum(map(p.rate, range(i + 1, p.STEPS + 1))) / mass
            out.append(
                f"| {arm} | {prev + 1}–{depth} | {i + 1:,} | {p.STEPS - i:,} | {fraction:.2%} |"
            )
    out.extend(
        [
            "",
            "Sum the scalar learning rates over the remaining updates and divide by their sum over the full pass. The upper blocks begin with fresh AdamW moments late in cosine decay. This is a schedule diagnostic. It does not measure parameter movement or establish causality. A controlled comparison would vary only the newly activated blocks’ local schedule while keeping the original baseline and target.",
        ]
    )
    return "\n".join(out)


def report(root):
    text = compare(*read(root))
    elapsed, cost = charges(root)
    return (
        text
        + f"""

![Growth and fixed controls](growth.svg)

## Service usage

The four small-model jobs occupied {elapsed:.2f} billed seconds in total ({elapsed / 3600:.4f} GPU-hours). The API attributed USD {cost:.6f} before any wallet promotions. This includes startup, data preparation, fixed controls, discarded probes and growth runs. It excludes time in the queue. Individual run timers are narrower.

[Protocol](../../small_horizon.md) · [Growth log](growth.log) · [All fixed depths](depths.md) · [Probe outcomes](forks.md)

Job records for [4 and 12](job.json), [8 and 6](middle.json), [forks](forks.json) and [growth](growth.json)."""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(report(parser.parse_args().root))
