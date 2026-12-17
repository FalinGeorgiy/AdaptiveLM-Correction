"""Exploratory paired costs at matched nominal training depths."""

import argparse
from pathlib import Path
from statistics import median

import moe_report as moe
import selective_plan as p
from selective_report import best, parameters, read_all
from stream_report import require


def parts(v):
    """Split a verified pass into disjoint measured intervals."""
    setup, fit, work, total = (v[k] for k in ("setup", "fit", "updates", "total"))
    result = (setup, work, fit - setup - work, total - fit)
    require(min(result) >= 0, "Non-monotone accounting")
    return result


def active(size, depth):
    w, _, vocab, *_ = p.SIZES[size]
    return depth * (12 * w * w + 9 * w) + w * (2 * vocab + 130)


def matched(candidate, reference, runs):
    pairs = [(r[candidate], r[reference]) for r in runs]

    def delta(k, scale=1.0):
        return median((a[k] - b[k]) * scale for a, b in pairs)

    return (
        delta("total"),
        delta("accuracy", 100),
        delta("bpb"),
        sum(a["total"] < b["total"] for a, b in pairs),
        sum(a["accuracy"] >= b["accuracy"] and a["bpb"] <= b["bpb"] for a, b in pairs),
    )


def render(root):
    data = {size: read_all(root, size) for size in p.SIZES}
    mixtures, fee, failed = moe.read(root)
    groups = {
        size: [t["runs"] for t in trials.values()] for size, trials in data.items()
    }
    out = [
        "# Where the selective schedules spend time",
        "",
        "This is an exploratory decomposition of the same runs. It adds no independent evidence. The registered pass criteria still apply.",
        "",
        "## Match the number of training block calls",
        "",
        "Using twelve blocks on one of every k updates and four otherwise averages 4 + 8/k blocks per update. Hence every8 matches fixed five and every4 matches fixed six in training block calls. The comparison does not match evaluation cost, kernel count, routing work, memory traffic or effective optimization steps for the upper layers. The upper eight blocks receive only one eighth or one quarter as many updates as the bottom four.",
        "",
        "Entries are medians of within-seed differences, selective minus fixed. Faster counts compare complete pass time. Quality counts require at least as much accuracy and no higher BPB on the same seed. No tolerance applies to these two diagnostic columns.",
        "",
        "| Study | Candidate | Fixed | Δ pass s | Δ accuracy (pp) | Δ BPB | Faster | At least as good on both metrics |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, runs, arms in [
        ("1.40M", groups["small"], [("every8", "5"), ("every4", "6")]),
        ("297M", groups["tokens"], [("every8", "5"), ("every4", "6")]),
        ("MoE study", list(mixtures.values()), [("Devery8", "D5"), ("Mevery8", "M5")]),
    ]:
        for candidate, reference in arms:
            dt, da, db, fast, quality = matched(candidate, reference, runs)
            out.append(
                f"| {label} | {candidate} | {reference} | {dt:+.3f} | {da:+.3f} | {db:+.5f} | {fast}/{len(runs)} | {quality}/{len(runs)} |"
            )
    out += [
        "",
        "## Dense pass decomposition",
        "",
        "Setup ends after transfer and the initial fingerprint. Updates include graph capture and switching. Other fit time includes evaluation, logging, AdamW verification and graph cleanup. Export covers saving, clearing model parameters, loading, hashing and scoring again. Columns are medians computed separately and need not add to the median total.",
        "",
        "| Study | Arm | Active at evaluation | Setup s | Updates s | Other fit s | Export s | Pass s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, runs in groups.items():
        require(active(size, 12) == parameters(size), "Resident mismatch")
        for k in p.ARMS:
            costs = [
                median(xs) for xs in zip(*(parts(r[k]) for r in runs), strict=True)
            ]
            times = " | ".join(f"{x:.3f}" for x in costs)
            out.append(
                f"| {size} | {k} | {active(size, p.evaluation_depth(k)):,} | {times} | {median(r[k]['total'] for r in runs):.3f} |"
            )
    out += [
        "",
        "Active counts include embedding and vocabulary matrices. All prefixes store the full network. For example, the 297M every8 model uses the four-block path on 896 of 1,024 updates. Only 128 updates train all 297M parameters. This differs from a compact architecture and from training the complete network throughout.",
        "",
        "## Required time reduction with unchanged endpoints",
        "",
        "For a candidate pass T and fastest eligible fixed pass F, the fraction of total time that must be removed to tie is max(0, 1 − F/T). A strict win requires a little more when F ≤ T. These numbers assume the control stays unchanged. Reducing time alone cannot repair a missed accuracy floor. This is a threshold calculation, not a forecast of achievable gains.",
        "",
        "| Study | Candidate | Median cut | Largest required cut |",
        "|---|---|---:|---:|",
    ]
    for size, runs, choose, keys in [
        ("small", groups["small"], best, p.SELECTIVE),
        ("tokens", groups["tokens"], best, p.SELECTIVE),
        ("mixture", list(mixtures.values()), moe.best, ("Mevery8",)),
    ]:
        for k in keys:
            cuts = [
                100 * max(0, 1 - r[choose(r)]["total"] / r[k]["total"]) for r in runs
            ]
            out.append(f"| {size} | {k} | {median(cuts):.2f}% | {max(cuts):.2f}% |")
    charges = [
        sum(t["job"]["cost"] for t in trials.values()) for trials in data.values()
    ]
    out += [
        "",
        "## Provider accounting",
        "",
        f"RTX A6000 charges before promotions were USD {charges[0]:.6f} for the small dense study, {charges[1]:.6f} for the code-token study, {fee:.6f} for the expert study and {failed:.6f} for the failed expert warm-ups. Total USD {sum(charges) + fee + failed:.6f}. Allocation charges include shared overhead. The within-arm clocks exclude shared setup. No production training cost is inferred.",
        "",
        "[Byte results](small.md) · [Code token results](tokens.md) · [Expert results](mixture.md)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(render(ap.parse_args().root))
