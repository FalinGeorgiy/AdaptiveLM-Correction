"""Small multiples of actual signal BPB checks by elapsed wall clock."""

import argparse
import math
from pathlib import Path

import prefix_protocol as p
from prefix_report import read_all
from replay_chart import GRAY, INK, header, rect, text

COLORS = {
    "4": "#71879B",
    "6": "#9369AA",
    "8": "#007667",
    "10": "#2A68B2",
    "12": INK,
    p.GROW: "#C54019",
}


def panel(x, y, seed, runs, zoom):
    tag = f"panel-{seed}-{int(zoom)}"
    w, h = 386, 165
    data = [v for r in runs.values() for v in r["curve"]]
    xmax = math.ceil(max(v["elapsed"] for v in data) / 10) * 10
    high = 2.00 if zoom else max(4.0, math.ceil(max(v["bpb"] for v in data) * 2) / 2)
    low = min(1.5, math.floor(min(v["bpb"] for v in data) * 10) / 10)

    def sx(t):
        return x + w * t / xmax

    def sy(z):
        return y + h * (high - z) / (high - low)

    print(
        f'<clipPath id="{tag}"><rect x="{x}" y="{y}" width="{w + 2}" height="{h}"/></clipPath>'
    )
    for i in range(5):
        val = low + (high - low) * i / 4
        rect(x, sy(val), w, 1, "#DAE3EA")
        text(
            x - 8,
            sy(val) + 4,
            f"{val:.3f}" if zoom else f"{val:.2f}",
            12,
            GRAY,
            anchor="end",
        )
        t = xmax * i / 4
        rect(sx(t), y, 1, h, "#DAE3EA")
        text(sx(t), y + h + 16, f"{t:g} s", 12, GRAY, anchor="middle")
    print(f'<g clip-path="url(#{tag})">')
    if zoom:
        print(
            f'<path d="M{x} {sy(p.BPB):.2f}h{w}" stroke="#805D00" stroke-dasharray="4 3"/>'
        )
    for arm, color in COLORS.items():
        points = runs[arm]["curve"]
        path = []
        for i, v in enumerate(points):
            xx, yy = sx(v["elapsed"]), sy(v["bpb"])
            path.append(f"M{xx:.2f},{yy:.2f}" if not i else f"H{xx:.2f}V{yy:.2f}")
        dash = ' stroke-dasharray="4 2"' if arm == p.GROW else ""
        width = 2.4 if arm == p.GROW else 1.65
        print(
            f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>'
        )
        last = points[-1]
        print(
            f'<circle cx="{sx(last["elapsed"]):.2f}" cy="{sy(last["bpb"]):.2f}" r="2.8" fill="{color}"/>'
        )
    print("</g>")


def chart(trials):
    header("Development BPB versus elapsed training time", 1130)
    text(
        32,
        71,
        "Lower is better. Each line holds the last completed check. The growth run activates all 12 blocks after update 2,048.",
        14,
        GRAY,
    )
    for i, (arm, color) in enumerate(COLORS.items()):
        text(
            32 + i * 158,
            103,
            "8 → 12" if arm == p.GROW else f"Fixed {arm}",
            16,
            color,
            True,
        )
    text(272, 142, "All checks", 16, INK, True, "middle")
    text(746, 142, "Detail below 2.00 BPB", 16, INK, True, "middle")
    for i, (seed, trial) in enumerate(trials.items()):
        y = 189 + 224 * i
        text(32, y - 12, f"Seed {seed}", 14, INK, True)
        panel(81, y, seed, trial["runs"], False)
        panel(557, y, seed, trial["runs"], True)
    text(
        32,
        1082,
        "The horizontal dashed line marks 1.65 BPB. A verified hit also requires at least 69% accuracy at the same check.",
        14,
        GRAY,
    )
    text(
        32,
        1107,
        "Timing includes checkpoint verification at a hit. Curves stop at the last score before the final export.",
        14,
        GRAY,
    )
    print("</g></svg>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    chart(read_all(ap.parse_args().root))
