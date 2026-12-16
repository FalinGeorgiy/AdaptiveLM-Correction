"""Small accessible figures, built without a graphics runtime."""

import math
from html import escape
from statistics import mean

INK = "#142e43"
MUTED = "#4c6575"
TEAL = "#00786a"
RUST = "#ba4929"
BLUE = "#265995"
PURPLE = "#735291"


def chart(records, curves, pairs, subsets):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="1000" role="img" aria-labelledby="title desc" viewBox="0 0 1140 1000">',
        '<title id="title">Cost and validation loss in three separate studies</title>',
        '<desc id="desc">The ten C pairs show lower time and higher mean loss after growth. Compact training costs less on both axes. Below, A learning curves and table sensitivity by data size use separate scales.</desc>',
        '<rect width="1140" height="1000" rx="16" fill="#f7fafc"/><g font-family="Helvetica,Arial,sans-serif">',
    ]

    def text(x, y, t, size=15, color=MUTED, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>'
        )

    def line(x, y, x1, y1, color="#d8e2eb", width=1):
        svg.append(
            f'<path d="M{x:.2f} {y:.2f}L{x1:.2f} {y1:.2f}" fill="none" stroke="{color}" stroke-width="{width}"/>'
        )

    def point(x, y, c, size=4, alpha=1):
        svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size}" fill="{c}" fill-opacity="{alpha}"/>'
        )

    def key(x, y, items):
        for name, c in items:
            point(x, y - 5, c, 5)
            text(x + 12, y, name, 16, INK)
            x += len(name) * 9 + 42

    def panel(left, top, name, xs, ys, log=False):
        text(left, top, name, 18, INK, True)
        x0 = left + 60
        y0 = top + 183
        transform = math.log10 if log else float

        def x(v):
            return x0 + 423 * (transform(v) - transform(xs[0])) / (
                transform(xs[-1]) - transform(xs[0])
            )

        def y(v):
            return y0 - 152 * (v - ys[0]) / (ys[-1] - ys[0])

        for v in ys:
            line(x0, y(v), x0 + 423, y(v))
            text(x0 - 10, y(v) + 5, f"{v:g}", 14, anchor="end")
        for v in xs:
            line(x(v), y0, x(v), y0 + 5, MUTED)
            text(round(x(v), 2), y0 + 23, f"{v:g}", 14, anchor="middle")
        return x, y

    text(
        32,
        43,
        "Growth saves time at eight updates. The compact model stays competitive.",
        27,
        INK,
        True,
    )
    text(
        32,
        74,
        "C   /   Validation bits per byte (lower is better)   /   Ten seed blocks on Tesla T4   /   Points show runs, bars show means",
        17,
    )
    key(40, 109, [("Wide + auto", BLUE), ("Grow", RUST), ("Compact", TEAL)])
    for col, (metric, title, ticks) in enumerate(
        [
            ("seconds", "Fit time in seconds", [0, 2, 4, 6, 8, 10, 12, 14]),
            (
                "model_TF",
                "Estimated matrix products in TFLOP (log scale)",
                [0.2, 0.5, 1, 2, 5, 10, 20, 40],
            ),
        ]
    ):
        x, y = panel(
            35 + 556 * col,
            147,
            title,
            ticks,
            [3.31, 3.315, 3.32, 3.325, 3.33, 3.335],
            bool(col),
        )
        for arm, c in [("wide-auto", BLUE), ("grow", RUST), ("context", TEAL)]:
            v = [
                r
                for r in records
                if r["study"].endswith("replication") and r["arm"] == arm
            ]
            for r in v:
                point(x(r[metric]), y(r["valid_bpb"]), c, 4, 0.54)
            u = x(mean(r[metric] for r in v))
            h = y(mean(r["valid_bpb"] for r in v))
            line(u - 10, h, u + 10, h, c, 3)
    line(32, 379, 1108, 379)
    text(32, 415, "What happens across epochs?", 25, INK, True)
    text(
        32,
        442,
        "A   /   Compact study on T4   /   Mean validation BPB by recorded epoch, four seeds   /   Lines join observed checkpoints",
        16,
    )
    key(
        40,
        474,
        [
            ("Random", BLUE),
            ("Two-byte", PURPLE),
            ("Three-byte", TEAL),
            ("Zero updates", RUST),
        ],
    )
    for col, (metric, title, ticks) in enumerate(
        [
            ("seconds", "Fit time in seconds", [0, 0.5, 1, 1.5, 2, 2.5, 3]),
            ("model_TF", "Estimated matrix products in TFLOP", [0, 1, 2, 3, 4]),
        ]
    ):
        x, y = panel(35 + 556 * col, 510, title, ticks, [2.5, 3.5, 4.5, 5.5, 6.5])
        for arm, c in [
            ("full", BLUE),
            ("count", PURPLE),
            ("context", TEAL),
            ("direct", RUST),
        ]:
            points = [
                r
                for r in curves
                if r["study"] == "contexts/t4" and r["split"] == "a" and r["arm"] == arm
            ]
            prev = None
            for epoch in sorted({r["epoch"] for r in points}):
                v = [r for r in points if r["epoch"] == epoch]
                a = x(mean(r[metric] for r in v))
                b = y(mean(r["valid_bpb"] for r in v))
                if prev:
                    line(*prev, a, b, c, 2)
                point(a, b, c, 4)
                prev = (a, b)
    line(32, 741, 1108, 741)
    x, y = panel(
        35,
        779,
        "Table validation BPB by training windows",
        [32, 64, 128, 256],
        [2.7, 3.05, 3.4, 3.75, 4.1],
        True,
    )
    for part, c in [("a", TEAL), ("b", BLUE), ("c", RUST)]:
        prev = None
        for r in subsets:
            if r["split"] != part:
                continue
            u, v = x(r["windows"]), y(r["mean_bpb"])
            if prev:
                line(*prev, u, v, c, 2)
            point(u, v, c)
            prev = (u, v)
    key(610, 807, [("Split A", TEAL), ("Split B", BLUE), ("Split C", RUST)])
    text(601, 854, "Ten nested draws at 32, 64 and 128 windows.", 17, INK)
    text(601, 882, "At 256 windows each study uses its entire training set.", 17, INK)
    text(601, 922, "Matrix counts include validation. They omit count fitting,", 16)
    text(601, 947, "optimizer overhead and memory traffic.", 16)
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"
