"""Plot observed step functions and selected block indices on a shared time grid."""

import argparse
import math
from pathlib import Path

import gradient_plan as g
from gradient_report import LABEL, best, read_all
from replay_chart import GRAY, INK, RUST, TEAL, header, rect, text

VIOLET = "#7549A2"


def chart(data, size):
    depth = g.SIZES[size][1]
    h = 200 + 260 * len(data)
    header(f"{LABEL[size]} · gradient routing", h)
    text(
        32,
        70,
        "Development BPB versus elapsed seconds. Dots mark reloaded checkpoints. Lower BPB is better.",
        15,
        GRAY,
    )
    for i, (label, color) in enumerate(
        [
            ("Best eligible fixed", INK),
            ("Gradient", RUST),
            ("Prefix", VIOLET),
            ("Full depth", TEAL),
        ]
    ):
        a = 32 + 176 * i
        rect(a, 96, 19, 4, color)
        text(a + 25, 103, label, 14, color, True)
    xmax = (
        math.ceil(
            max(v["total"] for t in data.values() for v in t["runs"].values()) / 10
        )
        * 10
    )
    scores = [
        x["bpb"] for t in data.values() for v in t["runs"].values() for x in v["curve"]
    ]
    low = math.floor(min(scores) * 10) / 10
    high = math.ceil(max(scores) * 10) / 10
    for i, (s, t) in enumerate(data.items()):
        r = t["runs"]
        x, y = 76, 166 + 260 * i
        w, hh = 457, 178
        text(32, y - 23, f"Seed {s}   ·   Best eligible fixed {best(r)}", 15, INK, True)
        text(613, y - 23, "Selected blocks between full updates", 15, INK, True)
        for j in range(5):
            a, b = x + w * j / 4, y + hh * j / 4
            rect(a, y, 1, hh, "#D6E4EB")
            rect(x, b, w, 1, "#D6E4EB")
            text(
                x - 8,
                b + 4,
                f"{high - (high - low) * j / 4:.2f}",
                12,
                GRAY,
                anchor="end",
            )
            text(a, y + hh + 17, f"{xmax * j / 4:g} s", 12, GRAY, anchor="middle")
        for k, color in [
            (g.fixed(size)[-1], TEAL),
            (best(r), INK),
            ("prefix", VIOLET),
            ("grad", RUST),
        ]:
            v = r[k]
            d = []
            for j, pt in enumerate(v["curve"]):
                a = x + w * pt["fit"] / xmax
                b = y + hh * (high - pt["bpb"]) / (high - low)
                c = x + w * pt["elapsed"] / xmax
                d.append(f"M{a:.2f},{b:.2f}" if not j else f"H{a:.2f}V{b:.2f}")
                if pt["sha"]:
                    d.append(f"H{c:.2f}")
                    print(f'<circle cx="{c:.2f}" cy="{b:.2f}" r="3.3" fill="{color}"/>')
            dash = ' stroke-dasharray="6 3"' if k == "grad" else ""
            print(
                f'<path d="{" ".join(d)}" stroke="{color}" stroke-width="2.1" fill="none"{dash}/>'
            )
        points = r["grad"]["curve"]
        dx, dy = 349 / len(points), hh / depth
        for j in range(depth):
            b = y + (depth - j - 1) * dy
            if j in (0, depth - 1) or (depth - j) % 5 == 0:
                text(606, b + dy / 2 + 4, str(j + 1), 11, GRAY, anchor="end")
            for z, pt in enumerate(points):
                rect(
                    613 + z * dx,
                    b,
                    dx - 1,
                    dy - 1,
                    RUST if j in pt["route"] else "#DEE8EF",
                )
        for z in range(len(points)):
            if z in (0, len(points) - 1) or (z + 1) % 4 == 0:
                text(
                    613 + (z + 0.5) * dx, y + hh + 17, z + 1, 11, GRAY, anchor="middle"
                )
    text(
        32,
        h - 50,
        "Left panels hold the last score until the next check. Only the two dots per route count for time to target.",
        14,
        GRAY,
    )
    text(
        32,
        h - 25,
        "Right panels use one-based block numbers vertically and 256-update periods horizontally. All blocks finish together.",
        14,
        GRAY,
    )
    print("</g></svg>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("size", choices=tuple(g.SIZES))
    args = ap.parse_args()
    chart(read_all(args.root, args.size), args.size)
