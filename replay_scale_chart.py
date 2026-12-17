"""BPB against the fit clock and estimated training work during the size screen."""

import argparse
import math
from pathlib import Path

from replay_chart import GRAY, INK, RUST, TEAL, header, rect, text
from replay_scale_report import read_all

COLORS = {
    "full-eager": INK,
    "full-graph": TEAL,
    "grow-eager": RUST,
    "grow-graph": "#7653A5",
}


def panel(x, y, cases, key):
    cap = max(max(row[key]) for row in cases.values())
    losses = [score[1] for r in cases.values() for score in r["metrics"]]
    low = math.floor(min(losses) * 10) / 10
    high = math.ceil(max(losses) * 10) / 10
    width, height = 336, 132
    for frac in [0, 0.5, 1]:
        py = y + height * frac
        px = x + width * frac
        rect(x, py, width, 1, "#DAE3EA")
        rect(px, y, 1, height, "#DAE3EA")
        text(x - 8, py + 4, f"{high - (high - low) * frac:.2f}", 12, GRAY, anchor="end")
        text(px, y + height + 18, f"{cap * frac:.2f}", 12, GRAY, anchor="middle")
    for arm in COLORS:
        row = cases[arm]
        points = [
            (x + width * value / cap, y + height * (high - score[1]) / (high - low))
            for value, score in zip(row[key], row["metrics"], strict=True)
        ]
        color = COLORS[arm]
        coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        dash = 'stroke-dasharray="5 4"' if arm.endswith("graph") else ""
        print(
            f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="2.1" {dash}/>'
        )
        for a, b in points:
            fill = "#F7FAFC" if dash else color
            print(
                f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="{fill}" stroke="{color}" stroke-width="1.6"/>'
            )


def plot(cases):
    header("Early learning on C/C++ source code", 986)
    text(
        32,
        72,
        "Development BPB ↓ at 48, 96, 144 and 192 updates. Growth switches after update 96. Axes vary by row.",
        15,
        GRAY,
    )
    for i, (name, color) in enumerate(COLORS.items()):
        text(32 + i * 178, 106, name.replace("-", " · "), 15, color, True)
    text(949, 106, "Dashed = CUDA Graphs", 14, GRAY, anchor="end")
    text(300, 144, "Elapsed fit time (seconds)", 16, INK, True, "middle")
    text(753, 144, "Estimated training TFLOP", 16, INK, True, "middle")
    for i, (label, arms) in enumerate(
        zip(("1.4M", "114M", "303M", "1B"), cases.values(), strict=True)
    ):
        y = 166 + i * 191
        text(22, y + 70, label, 16, INK, True)
        panel(130, y, arms, "times")
        panel(584, y, arms, "work")
    text(
        32,
        943,
        "One seed. Time includes setup and validation through each point, before final export. Work excludes validation and I/O.",
        14,
        GRAY,
    )
    text(
        32,
        967,
        "Overlapping curves can hide markers. Connecting lines show the order of checks. No quality threshold was tested.",
        14,
        GRAY,
    )
    print("</g></svg>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    plot(read_all(ap.parse_args().root)[0])
