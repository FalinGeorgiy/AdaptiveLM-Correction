"""Rebuild the four small-screen comparisons without plotting dependencies."""

import argparse
import math
from pathlib import Path

import small_plan as p
from small_report import audit


def chart(arms, growth=False, graphs=False):
    curves = [a["curve"] for a in arms]
    palette = {4: "#067666", 6: "#3858B1", 8: "#9849A4", 12: "#AC401D"}
    depths = [c[0]["depth"] for c in curves]
    colors = list(palette.values()) if growth else [palette[d] for d in depths]
    names = (
        ["4 blocks", "Staged", "Late", "12 blocks"]
        if growth
        else [f"{d} blocks" for d in depths]
    )
    if graphs:
        colors = ["#067666", "#3858B1"]
        names = ["Replay", "Eager"]
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="680" viewBox="0 0 1060 680" role="img" aria-labelledby="name description">'
    )
    print(
        '<title id="name">Development quality by elapsed time and training updates</title>'
    )
    print(
        '<desc id="description">Comparison of active block counts in a matched Transformer. Dashed lines mark joint quality thresholds.</desc>'
    )
    print(
        '<rect width="1060" height="680" fill="#FAFCFE"/><g font-family="Arial, Helvetica, sans-serif">'
    )

    def label(x, y, s, size=13, color="#53677B", anchor="start", weight=400):
        print(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
        )

    def line(x, y, r, b, color="#DCE4EC", width=1, dash="none"):
        print(
            f'<path d="M{x:.2f} {y:.2f} L{r:.2f} {b:.2f}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    ink = "#162D4A"
    label(
        30,
        40,
        "Full depth with and without graph replay"
        if graphs
        else "When does full depth help?",
        26,
        ink,
        weight=700,
    )
    label(
        30,
        66,
        "1.40M parameters   /   50.33M C and C++ byte predictions   /   one development seed",
        15,
    )
    for j, (color, name) in enumerate(zip(colors, names, strict=True)):
        x = 884 - 133 * (len(depths) - 1 - j)
        line(x, 36, x + 22, 36, color, 3)
        label(x + 30, 41, name, 16, color, weight=700)
    for y, key, title, scale, threshold in (
        (132, "bpb", "Bits per byte ↓", 1, p.TARGET),
        (398, "accuracy", "Accuracy ↑", 100, p.ACCURACY),
    ):
        values = [r[key] * scale for c in curves for r in c] + [scale * threshold]
        tick = 0.1 if key == "bpb" else 2
        lo = math.floor(min(values) / tick - 0.2) * tick
        high = math.ceil(max(values) / tick + 0.2) * tick

        def py(v):
            return y + 180 * (high - v) / (high - lo)

        for x, axis, stop, unit in (
            (
                80,
                "elapsed",
                math.ceil(max(c[-1]["elapsed"] for c in curves) / 20) * 20,
                "seconds",
            ),
            (602, "step", p.STEPS, "updates"),
        ):

            def px(v):
                return x + 415 * v / stop

            label(x, y - 20, title + "   /   " + unit, 16, ink, weight=700)
            for i in range(5):
                v = lo + i * (high - lo) / 4
                line(x, py(v), x + 415, py(v))
                label(
                    x - 10,
                    py(v) + 4,
                    f"{v:.2f}" if scale == 1 else f"{v:.1f}%",
                    anchor="end",
                )
                label(
                    px(stop * i / 4), y + 202, f"{stop * i / 4:,.0f}", anchor="middle"
                )
            ty = py(threshold * scale)
            line(x, ty, x + 415, ty, "#657A93", 1.3, "6 4")
            for c, color in zip(curves, colors, strict=True):
                pts = [(px(r[axis]), py(r[key] * scale)) for r in c]
                points = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
                print(
                    f'<polyline points="{points}" stroke="{color}" fill="none" stroke-linejoin="round" stroke-width="2.4"/>'
                )
                for a, b in pts:
                    print(
                        f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.7" fill="{color}" stroke="#FAFCFE" stroke-width="0.6"/>'
                    )
    label(
        30,
        638,
        "Dashed thresholds must be met together at one check. First point at 256 updates. No extrapolation beyond each run.",
        14,
    )
    label(
        30,
        660,
        "At equal updates, curves can overlap. All twelve blocks train in both runs. Pass timings include final checkpoint verification."
        if graphs
        else "Times shown at evaluation. Reported target times also include checkpoint writing, loading and rescoring.",
        14,
    )
    print("</g></svg>")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--growth", action="store_true")
    ap.add_argument("--graphs", action="store_true")
    args = ap.parse_args()
    if args.graphs:
        from small_compare import matched

        chart(list(matched(args.log, True)[2].values()), graphs=True)
    elif args.growth:
        from small_horizon_report import read

        fixed, schedules = read(args.log)
        chart([fixed[4], *schedules.values(), fixed[12]], True)
    elif args.log.is_dir():
        from small_frontier import load

        chart(list(load(args.log).values()))
    else:
        chart(audit(args.log.read_text())[2])
