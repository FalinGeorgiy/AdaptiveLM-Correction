"""Per-seed timing and observed BPB for the shared-expert experiment."""

import argparse
import math
from pathlib import Path

from moe_report import best, read
from replay_chart import GRAY, INK, RUST, TEAL, header, rect, text


def chart(data):
    header("Can sparse experts and selective depth beat a fixed model?", 808)
    text(
        32,
        74,
        "C/C++ next-byte prediction on RTX A6000. Lower BPB is better. Each panel shows one seed.",
        15,
        GRAY,
    )
    for i, (title, color) in enumerate(
        [
            ("Fastest eligible fixed", INK),
            ("MoE 12", TEAL),
            ("MoE every8", RUST),
            ("MoE 5", "#7C59AF"),
        ]
    ):
        x = 32 + 235 * i
        rect(x, 103, 23, 4, color)
        text(x + 32, 110, title, 15, color, True)
    xmax = math.ceil(max(a["total"] for r in data.values() for a in r.values()))
    groups = [
        list(dict.fromkeys([best(r), "M12", "Mevery8", "M5"])) for r in data.values()
    ]
    vals = [
        pt["bpb"]
        for r, keys in zip(data.values(), groups, strict=True)
        for k in keys
        for pt in r[k]["curve"]
    ]
    low = math.floor(min(vals) * 10) / 10
    high = math.ceil(max(vals) * 10) / 10
    for i, (seed, r) in enumerate(data.items()):
        x, y = 80 + (i % 2) * 480, 183 + (i // 2) * 278
        w, h = 374, 188
        text(
            x,
            y - 24,
            f"Seed {seed}   ·   Fastest eligible fixed {best(r)}",
            15,
            INK,
            True,
        )
        for j in range(5):
            a, b = x + w * j / 4, y + h * j / 4
            rect(a, y, 1, h, "#DAE3EA")
            rect(x, b, w, 1, "#DAE3EA")
            text(
                x - 8,
                b + 4,
                f"{high - (high - low) * j / 4:.2f}",
                12,
                GRAY,
                anchor="end",
            )
            text(a, y + h + 19, f"{xmax * j / 4:g} s", 12, GRAY, anchor="middle")
        for k in groups[i]:
            color = (
                INK
                if k == best(r)
                else {"M12": TEAL, "Mevery8": RUST, "M5": "#7C59AF"}[k]
            )
            d = []
            for j, pt in enumerate(r[k]["curve"]):
                a = x + w * pt["elapsed"] / xmax
                b = y + h * (high - pt["bpb"]) / (high - low)
                d.append(f"M{a:.2f},{b:.2f}" if not j else f"H{a:.2f}V{b:.2f}")
            c = x + w * r[k]["total"] / xmax
            print(
                f'<path d="{" ".join(d)}" fill="none" stroke="{color}" stroke-width="2.3"/>'
            )
            print(
                f'<line x1="{a:.2f}" y1="{b:.2f}" x2="{c:.2f}" y2="{b:.2f}" stroke="{color}" stroke-width="1.8" stroke-dasharray="3 3"/>'
            )
            print(f'<circle cx="{c:.2f}" cy="{b:.2f}" r="3.7" fill="{color}"/>')
    text(
        32,
        733,
        "Steps carry forward the latest development check. Dotted segments include export and verification.",
        15,
        GRAY,
    )
    text(
        32,
        759,
        "Dots mark the verified pass. The fixed reference must finish within two accuracy points of the best fixed score.",
        15,
        GRAY,
    )
    text(
        32,
        785,
        "D = dense. M = mixture. If M5 is the fastest qualifying fixed model, only its dark line is shown.",
        14,
        GRAY,
    )
    print("</g></svg>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    chart(read(ap.parse_args().root)[0])
