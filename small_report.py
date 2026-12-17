"""Audit a complete development pair, distinguishing time from update count."""

import argparse
import json
import math
import re
from pathlib import Path

import small_plan as p
from research import params
from stream_report import require

HASHES = {
    "train": "23289a74d865d65d34959dfce68cac6389fc9e7d124ed8d17a1548a91f19b119",
    "signal": "35403f0b085536b45752a0e691b6a40d82cd873acefebdb2f81ce5d247695de8",
}


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def audit(text, order=p.ARMS, *, seed=p.SEED):
    require(
        order in (p.ARMS, p.MIDDLE, p.GROWTH, p.LOCAL, p.BACKENDS, p.BACKENDS[::-1]),
        "Unexpected schedule",
    )
    lines = text.strip().splitlines()
    require(
        lines and lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1,
        "Missing or duplicate completion",
    )
    rows = [json.loads(s[6:]) for s in lines if s.startswith("SMALL ")]
    grid = range(p.CHECK, p.STEPS + 1, p.CHECK)
    block = ["start"] + ["point"] * len(grid) + ["end"]
    require(
        [r["kind"] for r in rows] == ["config", "data"] + block * 2,
        "Wrong or incomplete grid",
    )
    cfg, data = rows[:2]
    require(
        [cfg[k] for k in ("seed", "steps", "batch", "width", "depth")]
        == [seed, p.STEPS, p.BATCH, p.WIDTH, p.DEPTH],
        "Different design",
    )
    require(data["hashes"] == HASHES and 0 < data["setup"] < math.inf, "Different data")
    arms = []
    for j, arm in enumerate(order):
        start = 2 + j * len(block)
        records = rows[start : start + len(block)]
        require(all(r["arm"] == arm for r in records), "Unexpected order")
        init, *curve, end = records
        require(
            init["parameters"] == params(p.WIDTH, p.DEPTH)
            and digest(init["initial"])
            and digest(end["final"])
            and end["final"] != init["initial"],
            "Invalid weights",
        )
        require(0 < end["peak"] <= end["reserved"], "Invalid memory usage")
        last, hit = 0, None
        for step, r in zip(grid, curve, strict=True):
            require(
                r["step"] == step and r["depth"] == p.active(arm, step),
                "Wrong depth or step",
            )
            require(
                last < r["elapsed"] < end["total"] < math.inf
                and 0 <= r["accuracy"] <= 1
                and 0 <= r["bpb"] < math.inf
                and 0 <= r["train"] < math.inf,
                "Invalid point",
            )
            last = r["elapsed"]
            if (
                p.reached(r)
                and hit is None
                and (arm in p.DEPTHS or r["depth"] == p.DEPTH)
            ):
                require(
                    digest(r.get("checkpoint"))
                    and last < r.get("ready", 0) < end["total"],
                    "Missing reload",
                )
                hit = r
                last = r["ready"]
            else:
                require("ready" not in r and "checkpoint" not in r, "Spurious target")
        require(end["hit"] == (hit["step"] if hit else None), "Wrong target")
        arms.append(dict(initial=init["initial"], curve=curve, end=end, hit=hit))
    require(arms[0]["initial"] == arms[1]["initial"], "Mismatched starts")
    return cfg, data, arms


def lead(shallow, deep):
    return (
        shallow["bpb"] - deep["bpb"] >= p.MARGIN
        and deep["accuracy"] >= shallow["accuracy"]
    )


def persistent(pairs):
    first = None
    run = 0
    for shallow, deep in pairs:
        if lead(shallow, deep):
            if run == 0:
                first = deep["step"]
            run += 1
        else:
            first, run = None, 0
    return first if run >= 3 else None


def by_time(small, full):
    # At full-depth observation times, use only completed shallow checks.
    for deep in full:
        if small[0]["elapsed"] <= deep["elapsed"] <= small[-1]["elapsed"]:
            yield (
                next(r for r in reversed(small) if r["elapsed"] <= deep["elapsed"]),
                deep,
            )


def describe(cfg, data, arms):
    a, b = arms
    small, full = a["curve"], b["curve"]
    timed = list(by_time(small, full))
    paired = list(zip(small, full, strict=True))
    out = [
        f"# Small capacity screen on {cfg['gpu']}",
        "",
        f"Development only, seed {p.SEED}, four first. PyTorch {cfg['torch']}, CUDA {cfg['cuda']}, NumPy {cfg['numpy']}. Shared setup took {data['setup']:.2f} s.",
        "",
        "| Active blocks | Final BPB | Accuracy | Final verified s | Peak MiB | Joint target step | Verified target s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        end, r, hit = arm["end"], arm["curve"][-1], arm["hit"]
        target = f"{hit['step']} | {hit['ready']:.3f}" if hit else "miss | —"
        out.append(
            f"| {r['depth']} | {r['bpb']:.6f} | {100 * r['accuracy']:.3f}% | {end['total']:.3f} | {end['peak'] / 2**20:.1f} | {target} |"
        )
    out.extend(
        [
            "",
            f"The joint target requires BPB ≤ {p.TARGET} and accuracy ≥ {100 * p.ACCURACY:.0f}% at the same check, including verified reload.",
            "",
        ]
    )
    for label, seq in [("Matched updates", paired), ("Matched time", timed)]:
        wins = sum(lead(*pair) for pair in seq)
        step = persistent(seq)
        tail = (
            f"First step of a sustained final lead = {step}."
            if step
            else "No sustained final lead."
        )
        out.append(f"- {label}. Full led at {wins}/{len(seq)} checks. {tail}")
    out.extend(
        [
            "",
            "The time comparison uses the latest observed four-block score at each full-depth check within the common time window. A sustained final lead requires at least three consecutive qualifying checks through the end of the relevant sequence.",
            "",
            "![Development curves](curves.svg)",
            "",
            "[Conditional timing calculation](budget.md) · [Job record](job.json)",
            "",
            "This comparison has no growth arm, no conventional full-depth tuning and no sealed test scores. It cannot certify a twofold speedup or generalization. [Design](../../small_protocol.md) · [Raw measurements](run.log)",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    print(describe(*audit(ap.parse_args().log.read_text())))
