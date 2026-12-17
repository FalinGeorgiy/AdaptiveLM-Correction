"""Accuracy at each verified checkpoint, development BPB and chosen layer pairs."""

import math
import sys
from pathlib import Path

import tall_plan as t
from gradient_report import best
from replay_chart import GRAY, INK, RUST, TEAL, header, rect, text
from tall_report import read_all

PURPLE = "#7057AC"


def panel(x, y, rows, acc):
    w, h = 353, 169
    key = "accuracy" if acc else "bpb"
    target = t.TARGET[int(acc)]
    values = [
        pt[key]
        for r in rows.values()
        for a in ("grad", "prefix", "24", best(r))
        for pt in r[a]["curve"]
        if pt["sha"]
    ] + [target]
    unit = 0.025 if acc else 0.1
    low = math.floor(min(values) / unit) * unit
    high = math.ceil(max(values) / unit) * unit
    xmax = (
        math.ceil(max(v["total"] for r in rows.values() for v in r.values()) / 30) * 30
    )

    def xx(v):
        return x + w * v / xmax

    def yy(v):
        return y + h * (high - v) / (high - low)

    for j in range(5):
        a, b = x + w * j / 4, y + h * j / 4
        rect(a, y, 1, h, "#DFE7EA")
        rect(x, b, w, 1, "#DFE7EA")
        num = high - (high - low) * j / 4
        label = f"{num * 100:.1f}%" if acc else f"{num:.2f}"
        text(x - 6, b + 4, label, 12, GRAY, anchor="end")
        text(a, y + h + 16, f"{xmax * j / 4:g}s", 12, GRAY, anchor="middle")
    ty = yy(target)
    print(
        f'<path d="M{x},{ty:.2f}h{w}" stroke="{GRAY}" stroke-width="1.25" stroke-dasharray="3 4"/>'
    )

    def draw(r):
        refs = [("24", TEAL), ("prefix", PURPLE), ("grad", RUST), (best(r), INK)]
        for a, color in refs:
            if a == "24" and a == best(r):
                continue
            coords = [
                (xx(pt["elapsed"]), yy(pt[key])) for pt in r[a]["curve"] if pt["sha"]
            ]
            path = " ".join(
                (f"M{u:.2f},{v:.2f}" if not j else f"H{u:.2f}V{v:.2f}")
                for j, (u, v) in enumerate(coords)
            )
            dash = ' stroke-dasharray="5 3"' if a == "grad" else ""
            print(
                f'<path d="{path}" stroke="{color}" stroke-width="1.9" fill="none"{dash}/>'
            )
            for u, v in coords:
                print(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="2.6" fill="{color}"/>')

    return draw


def chart(data):
    header("100.66M code tokens · verified checkpoints", 1150)
    text(
        32,
        74,
        "Elapsed seconds include selection, evaluation, saving, reloading and rescoring. Dotted lines show joint thresholds.",
        14,
        GRAY,
    )
    for j, (name, color) in enumerate(
        [
            ("Best eligible fixed", INK),
            ("Gradient", RUST),
            ("Prefix", PURPLE),
            ("Full depth", TEAL),
        ]
    ):
        a = 32 + 220 * j
        rect(a, 102, 24, 4, color)
        text(a + 33, 108, name, 15, color, True)
    rows = {s: v["runs"] for s, v in data.items()}
    text(259, 148, "Token accuracy · higher is better", 15, INK, True, "middle")
    text(731, 148, "BPB · lower is better", 15, INK, True, "middle")
    for j, (seed, r) in enumerate(rows.items()):
        y = 193 + j * 237
        text(
            32,
            y - 15,
            f"Seed {seed}   ·   Best eligible fixed depth {best(r)}",
            14,
            INK,
            True,
        )
        panel(84, y, rows, True)(r)
        panel(550, y, rows, False)(r)
    text(32, 914, "Second selected block by period", 17, INK, True)
    text(
        32,
        938,
        "Block 1 stays active. The numbers below show the other block during the sparse part of each 256-step period.",
        14,
        GRAY,
    )
    for i, (seed, r) in enumerate(rows.items()):
        for j, pt in enumerate(r["grad"]["curve"]):
            row, col = divmod(j, 24)
            y = 959 + i * 55 + 23 * row
            if row == 0:
                text(32, y + 22, seed, 14, INK, True)
            x = 124 + col * 35
            layer = pt["route"][1] + 1
            rect(x, y, 33, 21, "#DFE7EA" if layer == 2 else "#FFDECD")
            text(x + 16.5, y + 15, layer, 12, INK, False, "middle")
    text(
        32,
        1134,
        "Read periods 1–24 left to right on the first line for each seed, then 25–48 on the next line.",
        13,
        GRAY,
    )
    print("</g></svg>")


if __name__ == "__main__":
    chart(read_all(Path(sys.argv[1])))
