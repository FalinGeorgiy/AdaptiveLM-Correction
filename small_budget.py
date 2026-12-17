"""Necessary shallow fraction under a two-rate timing model, not an outcome forecast."""

import argparse
import math
from pathlib import Path
from statistics import median

from small_report import audit


def typical_step(rows):
    # Consecutive checks include routine validation. Exclude first setup,
    # and remove the single target-save interval before taking a median.
    return median(
        (b["elapsed"] - a.get("ready", a["elapsed"])) / (b["step"] - a["step"])
        for a, b in zip(rows, rows[1:])
    )


def fraction(ratio, steps_ratio=1.0, overhead=0.0, speed=2.0):
    """T_growth / T_full = k * (1 - f * (1-r)) + h.

    k denotes candidate/full step counts, r is the typical short/full step ratio.
    h is extra elapsed time as a fraction of baseline time. Values above one
    are infeasible for this simplified constant-rate model.
    """
    if not all(math.isfinite(v) for v in (ratio, steps_ratio, overhead, speed)) or (
        ratio <= 0 or steps_ratio <= 0 or overhead < 0 or speed <= 1
    ):
        raise ValueError("Invalid budget assumptions")
    if steps_ratio + overhead <= 1 / speed:
        return 0.0
    if ratio >= 1:
        return math.inf
    return (1 - (1 / speed - overhead) / steps_ratio) / (1 - ratio)


def report(arms):
    a, b = [typical_step(r["curve"]) for r in arms]
    rows = [
        "# Conditional two-rate calculation",
        "",
        f"Median time per update including routine evaluation was {a * 1000:.3f} ms at four blocks and {b * 1000:.3f} ms at full depth. Short/full ratio r = {a / b:.4f}.",
        "",
        "For k = candidate steps / full steps, f = fraction of candidate steps at shallow depth, and h = extra cost divided by full time, the approximation is",
        "",
        "    T_candidate / T_full ≈ k [1 − f (1 − r)] + h",
        "",
        "The table gives the smallest shallow fraction that satisfies the twofold timing condition. The full model must still be updated. A fraction at or above 100% rules out a valid switch in this model.",
        "",
        "| Candidate steps / full | No extra cost | Extra cost of 5% |",
        "|---:|---:|---:|",
    ]
    for k in (0.8, 1.0, 1.2):
        values = [fraction(a / b, k, h) for h in (0.0, 0.05)]
        cells = [f"{v * 100:.1f}%" if v < 1 else "infeasible" for v in values]
        rows.append(f"| {k:.1f} | {cells[0]} | {cells[1]} |")
    rows.extend(
        [
            "",
            "The medians omit initial setup and the one-time verified target save. Costs need to be measured end to end for every real candidate. Faster convergence can change k, and method-specific probes can change h. The calculation does not predict quality or establish an observed speedup.",
        ]
    )
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    print(report(audit(ap.parse_args().log.read_text())[2]))
