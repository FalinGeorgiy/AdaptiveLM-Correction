"""Plot paired training costs from sampling_report.analyze without plotting packages."""

import math
from xml.etree import ElementTree as ET


def chart(rows):
    colors = {"uniform": "#3951aa", "balanced": "#00745e"}
    ink, muted = "#192c33", "#52676e"
    metrics = {"hit_s": "Elapsed time", "hit_targets": "Training bytes predicted"}
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="920",
        height="548",
        viewBox="0 0 920 548",
        role="img",
        **{"aria-labelledby": "title desc"},
    )
    ET.SubElement(
        root, "title", id="title"
    ).text = "Cost to reach the validation target"
    ET.SubElement(root, "desc", id="desc").text = (
        "Paired measurements by split and seed. Both panels show percentages of full training. "
        "Lower values mean less work or less time. Misses have no marker. The table gives raw values."
    )
    ET.SubElement(root, "rect", width="920", height="548", rx="14", fill="#f7faf9")

    def label(x, y, value, size=14, color=ink, weight=400, anchor="start"):
        el = ET.SubElement(
            root,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-family": "Arial, sans-serif",
                "font-size": str(size),
                "text-anchor": anchor,
                "font-weight": str(weight),
            },
        )
        el.text = str(value)

    label(26, 38, "Cost to reach the validation target", 24, weight=700)
    label(
        26,
        66,
        "Each run is relative to full training with the same seed. Lower is better.",
        15,
        muted,
    )
    for i, mode in enumerate(colors):
        x = 680 + 108 * i
        ET.SubElement(root, "circle", cx=str(x), cy="31", r="5", fill=colors[mode])
        label(x + 11, 36, mode.title(), 15, colors[mode], 700)
    label(26, 109, "Split / seed", 15, weight=700)
    for i, row in enumerate(rows):
        y = 177 + 60 * i + (16 if i >= 3 else 0)
        if i % 2 == 0:
            ET.SubElement(
                root,
                "rect",
                x="14",
                y=str(y - 28),
                width="892",
                height="56",
                rx="6",
                fill="#eaf1f0",
            )
        label(26, y + 5, f"{row['split'].upper()} / {row['seed']}", 16, weight=700)
    for col, (key, title) in enumerate(metrics.items()):
        left = 144 + 385 * col
        width = 280
        label(left, 109, title, 17, weight=700)
        points = []
        for i, row in enumerate(rows):
            arms = row["arms"]
            for j, mode in enumerate(colors):
                val = arms[mode][key]
                ratio = None if val is None else 100 * val / arms["full"][key]
                y = 177 + 60 * i + (16 if i >= 3 else 0) + 20 * j - 10
                points.append((y, mode, ratio))
        values = [r for _, _, r in points if r is not None] + [90, 110]
        tick = max(10, math.ceil((max(values) - min(values)) / 50) * 10)
        lo = math.floor((min(values) - 100) / tick)
        hi = math.ceil((max(values) - 100) / tick)

        def x(v):
            return round(left + width * ((v - 100) / tick - lo) / (hi - lo), 2)

        for t in range(lo, hi + 1):
            v = 100 + t * tick
            label(
                x(v),
                139,
                f"{v}%",
                13,
                ink if not t else muted,
                700 if not t else 400,
                "middle",
            )
            ET.SubElement(
                root,
                "path",
                d=f"M{x(v)} 149 V521",
                stroke="#6b8387" if not t else "#cededc",
            )
        for y, mode, value in points:
            color = colors[mode]
            text = "Miss" if value is None else f"{value:.1f}%"
            label(left + width + 78, y + 5, text, 14, color, 700, "end")
            if value is not None:
                ET.SubElement(
                    root,
                    "path",
                    d=f"M{x(100)} {y} H{x(value)}",
                    stroke=color,
                    **{"stroke-width": "3"},
                )
                ET.SubElement(
                    root, "circle", cx=str(x(value)), cy=str(y), r="5", fill=color
                )
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
