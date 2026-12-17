"""Small SVG charts for the matched execution and controller reports."""

import argparse
import math
from pathlib import Path
from statistics import median

from replay_depth_report import ARMS, depth_set
from replay_report import SEEDS, read_pairs

INK, GRAY, RUST, TEAL = "#132B43", "#4C6577", "#AB4929", "#007667"


def text(x, y, body, size=15, color=INK, bold=False, anchor="start"):
    print(
        f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" font-size="{size}" fill="{color}">{body}</text>'
    )


def rect(x, y, width, height, fill):
    print(
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{fill}" rx="3"/>'
    )


def header(title, height):
    print(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" role="img"><title>{title}</title>'
    )
    rect(0, 0, 1000, height, "#F7FAFC")
    print('<g font-family="Arial, Helvetica, sans-serif">')
    text(32, 43, title, 25, bold=True)


def paired(pairs):
    header("Verified pass time on one RTX A6000 per pair", 432)
    text(
        32,
        71,
        "Same 1.40M model and input stream within each seed. Shorter bars mean less time.",
        15,
        GRAY,
    )
    cap = (
        math.ceil(
            max(r[a]["end"]["total"] for r in pairs for a in ("eager", "graph")) / 50
        )
        * 50
    )
    for i in range(6):
        x = 216 + 114 * i
        rect(x, 120, 1, 242, "#DFE6EF")
        text(x, 109, f"{cap * i / 5:.0f} s", 13, GRAY, anchor="middle")
    for i, row in enumerate(pairs):
        y = 131 + i * 84
        text(32, y + 21, row["seed"], 17, bold=True)
        text(32, y + 42, row["first"] + " first", 13, GRAY)
        for j, (arm, label, color) in enumerate(
            [("eager", "Eager", RUST), ("graph", "Replay", TEAL)]
        ):
            sec = row[arm]["end"]["total"]
            width = 570 * sec / cap
            text(199, y + 16 + 28 * j, label, 14, color, True, "end")
            rect(216, y + j * 28, width, 21, color)
            text(226 + width, y + 16 + j * 28, f"{sec:.2f} s", 14, INK)
        text(969, y + 32, f"{row['ratio']:.2f}×", 21, bold=True, anchor="end")
    text(
        32,
        403,
        "Includes setup, graph capture, validation, checkpoint writing and reload. Pass times do not imply target attainment.",
        14,
        GRAY,
    )
    print("</g></svg>")


def controllers(trials):
    header("Fixed and changing depth with graph replay", 624)
    text(
        32,
        73,
        "Medians across three paired seeds. Each time ratio is relative to full depth on the same allocation.",
        15,
        GRAY,
    )
    for x, label in [
        (32, "Schedule"),
        (184, "Pass seconds"),
        (581, "Ratio"),
        (704, "BPB ↓"),
        (837, "Accuracy"),
        (962, "Hits"),
    ]:
        text(x, 115, label, 14, GRAY, True, "start" if x < 500 else "end")
    med = {a: median(r[a]["total"] for r in trials) for a in ARMS}
    cap = max(med.values())
    for i, a in enumerate(ARMS):
        y = 142 + i * 41
        ratio = median(r["graph"]["total"] / r[a]["total"] for r in trials)
        bpb = median(r[a]["curve"][-1]["bpb"] for r in trials)
        acc = median(r[a]["curve"][-1]["accuracy"] for r in trials)
        hits = sum(bool(r[a]["hit"]) for r in trials)
        color = (
            INK
            if a == "graph"
            else (TEAL if a in ("four", "six", "eight") else "#4B63A6")
        )
        text(32, y + 14, ("Full" if a == "graph" else a.capitalize()), 16, color, True)
        width = 245 * med[a] / cap
        rect(184, y, width, 19, color)
        text(193 + width, y + 14, f"{med[a]:.2f}", 14)
        for x, label in [
            (581, f"{ratio:.2f}×"),
            (704, f"{bpb:.4f}"),
            (837, f"{acc * 100:.2f}%"),
            (962, f"{hits}/3"),
        ]:
            text(x, y + 14, label, 15, INK, False, "end")
    text(
        32,
        574,
        "Hits require BPB ≤ 1.65 and accuracy ≥ 69% together. Growth methods must reach all 12 blocks to qualify.",
        14,
        GRAY,
    )
    text(
        32,
        599,
        "A shorter pass alone cannot establish equal quality. The signal split is for development only.",
        14,
        GRAY,
    )
    print("</g></svg>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--depth", action="store_true")
    args = ap.parse_args()
    if args.depth:
        controllers([depth_set(args.root, s)[0] for s in SEEDS])
    else:
        paired(read_pairs(args.root))
