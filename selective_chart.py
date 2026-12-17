"""Show every recorded BPB and time without interpolation or endpoint extension."""

import argparse
import math
from pathlib import Path

from replay_chart import GRAY, INK, header, rect, text
from selective_report import read_all

COLORS = {
    "4": "#909BA3",
    "5": "#7362B1",
    "6": "#007667",
    "10": "#3576AD",
    "12": INK,
    "freeze": "#9A466E",
    "every4": "#BB7A00",
    "every8": "#C23911",
}


def chart(data, size):
    heading = "Byte model · 1.40M" if size == "small" else "Code token model · 297M"
    header(heading + " parameters", 1160)
    text(
        32,
        73,
        "Development BPB versus elapsed seconds. Lower error is better. Each row is a separate paired seed.",
        15,
        GRAY,
    )
    for i, (k, color) in enumerate(COLORS.items()):
        text(32 + 119 * i, 110, "Fixed " + k if k.isdigit() else k, 15, color, True)
    text(270, 148, "All checks", 16, INK, True, "middle")
    text(744, 148, "Detail near final scores", 16, INK, True, "middle")
    points = [v for t in data.values() for r in t["runs"].values() for v in r["curve"]]
    xmax = math.ceil(max(v["elapsed"] for v in points) / 10) * 10
    low = math.floor(min(v["bpb"] for v in points) * 10) / 10
    cap = math.ceil(max(v["bpb"] for v in points) * 10) / 10
    end = max(r["bpb"] for t in data.values() for r in t["runs"].values())
    detail = min(cap, max(low + 0.3, math.ceil(end * 10) / 10 + 0.1))
    for i, (seed, t) in enumerate(data.items()):
        y = 193 + i * 228
        text(32, y - 12, f"Seed {seed}", 14, INK, True)
        for x, high in [(82, cap), (565, detail)]:
            panel(x, y, xmax, low, high, t["runs"])
    text(
        32,
        1112,
        "Steps hold the last completed score until the next check. Time includes setup and graph captures, before export.",
        14,
        GRAY,
    )
    text(
        32,
        1136,
        "Selective schedules are scored at all twelve blocks. Dashed lines indicate intermittent full-depth updates.",
        14,
        GRAY,
    )
    print("</g></svg>")


def panel(x, y, xmax, low, high, runs):
    w, h = 384, 166
    tag = f"p{x}-{y}"
    print(
        f'<clipPath id="{tag}"><rect x="{x}" y="{y}" width="{w + 3}" height="{h + 1}"/></clipPath>'
    )
    for i in range(5):
        a, b = x + w * i / 4, y + h * i / 4
        rect(x, b, w, 1, "#DAE3EA")
        rect(a, y, 1, h, "#DAE3EA")
        text(x - 8, b + 4, f"{high - (high - low) * i / 4:.3f}", 12, GRAY, anchor="end")
        text(a, y + h + 16, f"{xmax * i / 4:g} s", 12, GRAY, anchor="middle")
    print(f'<g clip-path="url(#{tag})">')
    for arm, color in COLORS.items():
        path = []
        for j, r in enumerate(runs[arm]["curve"]):
            a = x + w * r["elapsed"] / xmax
            b = y + h * (high - r["bpb"]) / (high - low)
            path.append(f"M{a:.2f},{b:.2f}" if not j else f"H{a:.2f}V{b:.2f}")
        dash = ' stroke-dasharray="5 2"' if arm.startswith("every") else ""
        width = 2.2 if arm.startswith("every") else 1.6
        print(
            f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>'
        )
        print(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.7" fill="{color}"/>')
    print("</g>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("size", choices=("small", "tokens"))
    args = ap.parse_args()
    chart(read_all(args.root, args.size), args.size)
