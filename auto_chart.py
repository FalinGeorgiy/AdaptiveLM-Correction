"""Small, dependency-free views of the independent watch partition."""

import math


def draw(meta, runs):
    names = ("full", "auto", "four")
    colors = ("#AF5024", "#00776C", "#244D9C")
    ink = "#182F49"
    muted = "#51657F"
    grid = "#D0DBE6"
    curves = [runs[k]["curve"][1:] for k in names]
    # The initial random point is omitted to show later differences.
    steps = [v["step"] for v in curves[0]]
    loss = [[x["watch"]["bpb"] for x in c] for c in curves]
    secs = [[x["elapsed_s"] for x in c] for c in curves]
    stop = steps[-1]
    enabled = runs["auto"]["short"]
    lower = math.floor(min(map(min, loss)) * 10 - 0.4) / 10
    span = math.ceil((max(map(max, loss)) - lower + 0.02) * 2) / 2
    endtime = math.ceil(max(map(max, secs)) / 100) * 100
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="688" viewBox="0 0 1120 688" role="img" aria-labelledby="title">'
    )
    print(
        '<title id="title">Watch loss by elapsed time and update, and loss difference from four active blocks</title>'
    )
    print(
        '<rect width="1120" height="688" rx="14" fill="#F8FAFC"/><g font-family="Arial, Helvetica, sans-serif">'
    )

    def label(x, y, s, size=14, color=ink, bold=False, anchor="start"):
        print(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, xx, yy, color=grid, w=1, dash=False):
        style = ' stroke-dasharray="6 5"' if dash else ""
        print(
            f'<path d="M{x:.2f} {y:.2f}L{xx:.2f} {yy:.2f}" stroke="{color}" stroke-width="{w}"{style}/>'
        )

    def trace(xx, yy, index):
        pairs = list(zip(xx, yy, strict=True))
        pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in pairs)
        print(
            f'<polyline points="{pts}" stroke="{colors[index]}" fill="none" stroke-width="2.4" stroke-linejoin="round"/>'
        )
        for x, y in pairs:
            print(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.65" fill="{colors[index]}" stroke="#F8FAFC" stroke-width="0.5"/>'
            )

    label(32, 42, f"{meta['size']}   /   8,192 updates on C and C++", 25, bold=True)
    label(32, 69, "Watch bits per byte, lower is better", 16, muted)
    for i, title in enumerate(("Full depth", "Automatic", "Four blocks")):
        x = 582 + 166 * i
        line(x, 46, x + 26, 46, colors[i], 3)
        label(x + 35, 51, title, 15, colors[i], True)

    def y(v):
        return 326 - 198 * (v - lower) / span

    for side, left in enumerate((76, 627)):
        right = left + 446
        lim = stop if side else endtime

        def px(n):
            return left + (right - left) * n / lim

        label(left, 108, ("Elapsed fit seconds", "Updates")[side], 17, bold=True)
        for j in range(6):
            v = lower + span * j / 5
            line(left, y(v), right, y(v))
            label(left - 12, y(v) + 4, f"{v:.1f}", 13, muted, anchor="end")
        for j in range(5):
            n = j * lim / 4
            label(px(n), 350, f"{n:,.0f}", 13, muted, anchor="middle")
        if lower < 1.8 < lower + span:
            line(left, y(1.8), right, y(1.8), "#7F6330", 1.3, True)
        if side and enabled < stop:
            line(px(enabled), 128, px(enabled), 326, muted, 1.3, True)
            label(
                px(enabled) + (7 if enabled < stop * 0.7 else -7),
                146,
                "Activate",
                13,
                muted,
                anchor="start" if enabled < stop * 0.7 else "end",
            )
        for i in (0, 2, 1):
            trace(
                [px(t) for t in (steps if side else secs[i])],
                [y(v) for v in loss[i]],
                i,
            )
    label(32, 400, "Loss minus four active blocks at equal updates", 18, bold=True)
    label(1073, 400, "Below zero favors the deeper model", 14, muted, anchor="end")
    diff = [
        [a - b for a, b in zip(series, loss[2], strict=True)] for series in loss[:2]
    ]
    lo = math.floor(min(0, min(map(min, diff))) * 50 - 0.2) / 50
    hi = math.ceil(max(0, max(map(max, diff))) * 50 + 0.2) / 50

    def y2(v):
        return 578 - 148 * (v - lo) / (hi - lo)

    def x2(v):
        return 76 + (1073 - 76) * v / stop

    for j in range(5):
        val = lo + j * (hi - lo) / 4
        line(76, y2(val), 1073, y2(val))
        label(
            64,
            y2(val) + 4,
            f"{val:+.3f}" if abs(val) > 1e-6 else "0",
            13,
            muted,
            anchor="end",
        )
    line(76, y2(0), 1073, y2(0), muted, 1.3)
    if enabled < stop:
        line(x2(enabled), 430, x2(enabled), 578, muted, 1.3, True)
    for j in range(9):
        label(x2(stop * j / 8), 603, f"{stop * j / 8:,.0f}", 13, muted, anchor="middle")
    for i, d in enumerate(diff):
        trace([x2(v) for v in steps], [y2(v) for v in d], i)
    label(
        32,
        643,
        "One seed. Points start at update 256. The horizontal dashed line marks 1.80 BPB. Timers exclude checkpoint I/O.",
        14,
        muted,
    )
    label(
        32,
        665,
        "The vertical line marks the automatic switch. Before it, automatic and four-block runs train the same depth independently."
        if enabled < stop
        else "The automatic run never reached full depth.",
        14,
        muted,
    )
    print("</g></svg>")
