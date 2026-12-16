"""Plot the measured grid without smoothing or extrapolation."""

import math
from statistics import mean

import stream_plan as p
from research import interval


def chart(pairs):
    colors = ["#1C52A1", "#008369"]
    ink = "#182F49"
    muted = "#50657C"
    stages = list(zip(*pairs, strict=True))

    def avg(group, k):
        return [
            mean(step[k] for step in xs)
            for xs in zip(*(r["curve"][1:] for r in group), strict=True)
        ]

    values = [avg(g, "bpb") for g in stages]
    times = [avg(g, "elapsed_s") for g in stages]
    steps = avg(stages[0], "step")
    start = math.floor(min(map(min, values)) * 5 - 0.1) / 5
    scale = math.ceil((max(map(max, values)) - start + 0.04) * 2) / 2
    xmax = math.ceil(max(map(max, times)) / 20) * 20
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="675" viewBox="0 0 1120 675" role="img" aria-labelledby="title">'
    )
    print(
        '<title id="title">Mean validation bits per byte by elapsed time and update, and the paired change in validation loss</title>'
    )
    print(
        '<rect width="1120" height="675" fill="#F8FAFC" rx="14"/><g font-family="Arial, Helvetica, sans-serif">'
    )

    def label(x, y, s, size=14, color=ink, bold=False, anchor="start"):
        print(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{s}</text>'
        )

    def line(x, y, x1, y1, color="#D6DEE8", width=1, dash=False):
        style = ' stroke-dasharray="6 5"' if dash else ""
        print(
            f'<path d="M{x:.2f} {y:.2f} L{x1:.2f} {y1:.2f}" stroke="{color}" stroke-width="{width}"{style}/>'
        )

    def trace(xx, yy, c):
        point = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xx, yy, strict=True))
        print(
            f'<polyline points="{point}" stroke="{c}" fill="none" stroke-width="2.7" stroke-linejoin="round"/>'
        )
        for x, y in zip(xx, yy, strict=True):
            print(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.1" fill="{c}"/>')

    label(32, 41, "One pass over 2.10 million training targets", 26, bold=True)
    label(32, 69, "Validation BPB  /  lower is better", 16, muted)
    for i, title in enumerate(["16 blocks throughout", "4 blocks, then 16"]):
        left = 655 + i * 238
        line(left, 46, left + 27, 46, colors[i], 3)
        label(left + 37, 51, title, 15, colors[i], True)

    def y(v):
        return 332 - 207 * (v - start) / scale

    for side, left in enumerate((77, 629)):
        end = left + 446
        lim = (xmax, p.STEPS)[side]

        def x(t):
            return left + (end - left) * t / lim

        label(left, 105, ("Elapsed seconds", "Optimizer updates")[side], 17, bold=True)
        for j in range(6):
            val = start + scale * j / 5
            line(left, y(val), end, y(val))
            label(left - 12, y(val) + 4, f"{val:.1f}", 13, muted, anchor="end")
        for j in range(5):
            n = j * lim / 4
            label(x(n), 356, f"{n:.0f}", 13, muted, anchor="middle")
        line(left, y(p.TARGET), end, y(p.TARGET), "#886022", 1.3, True)
        if side:
            line(x(p.SWITCH), 125, x(p.SWITCH), 332, muted, 1, True)
            label(x(p.SWITCH) - 6, 144, "Enable 12 blocks", 13, muted, anchor="end")
        for g in range(2):
            trace(
                [x(t) for t in (steps if side else times[g])],
                [y(v) for v in values[g]],
                colors[g],
            )
    label(32, 404, "Growth minus full depth at the same update", 18, bold=True)
    label(1075, 404, "95% paired t intervals", 14, muted, anchor="end")
    stats = [
        interval([b["curve"][i]["bpb"] - a["curve"][i]["bpb"] for a, b in pairs])
        for i in range(1, len(steps) + 1)
    ]
    low = min(0, min(s["t_low"] for s in stats))
    high = max(0, max(s["t_high"] for s in stats))
    low = math.floor(low * 20 - 0.01) / 20
    span = math.ceil((high - low + 0.01) * 5) / 5

    def y2(v):
        return 575 - 142 * (v - low) / span

    for i in range(5):
        val = low + span * i / 4
        line(77, y2(val), 1075, y2(val))
        label(
            64,
            y2(val) + 4,
            f"{val:+.2f}" if abs(val) > 0.0001 else "0",
            13,
            muted,
            anchor="end",
        )
    line(77, y2(0), 1075, y2(0), muted, 1.3)
    for j, (step, s) in enumerate(zip(steps, stats, strict=True)):
        h = 102 + j * 63.3
        color = colors[int(s["estimate"] < 0)]
        line(h, y2(s["t_low"]), h, y2(s["t_high"]), color, 2)
        for k in ("t_low", "t_high"):
            line(h - 5, y2(s[k]), h + 5, y2(s[k]), color, 1.5)
        print(
            f'<circle cx="{h:.2f}" cy="{y2(s["estimate"]):.2f}" r="4.3" fill="{color}"/>'
        )
        label(h, 599, str(int(step)), 12, muted, anchor="middle")
    label(
        32,
        634,
        "Four matched seeds. Points start at update 128. The dashed horizontal line marks 2.50 BPB.",
        14,
        muted,
    )
    label(
        32,
        655,
        "All validation passes use 16 blocks. Negative differences favor growth. Intervals describe seed variation on this split.",
        14,
        muted,
    )
    print("</g></svg>")
