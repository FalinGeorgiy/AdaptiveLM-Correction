"""Small, self-contained SVG for the count study on GitHub."""

from xml.etree import ElementTree as ET


def chart(data):
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="940",
        height="434",
        viewBox="0 0 940 434",
        role="img",
        **{"aria-labelledby": "title desc"},
    )
    ET.SubElement(
        root, "title", id="title"
    ).text = "Training time and final test loss by split"
    ET.SubElement(root, "desc", id="desc").text = (
        "The first panel shows median elapsed seconds. The second shows mean test loss, "
        "including the table and initialized model before optimization. Lower is better."
    )
    ink = "#142e37"
    gray = "#46616c"
    green = "#00735b"
    blue = "#385597"

    def label(x, y, s, size=14, color=ink, weight=400):
        el = ET.SubElement(
            root,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-family": "Arial, sans-serif",
                "font-size": str(size),
                "font-weight": str(weight),
            },
        )
        el.text = s

    def box(x, y, w, h, fill, rx=4):
        ET.SubElement(
            root,
            "rect",
            x=str(x),
            y=str(y),
            width=f"{w:.2f}",
            height=str(h),
            fill=fill,
            rx=str(rx),
        )

    def bar(x, y, value, limit, color, text):
        box(x, y - 11, 181, 12, "#e3ebeb")
        box(x, y - 11, 181 * value / limit, 12, color)
        label(x + 192, y, text, 14, color, 700)

    box(0, 0, 940, 434, "#f7faf9", 16)
    label(26, 38, "Median training time", 21, ink, 700)
    label(26, 62, "Seconds per run  /  lower is better", 14, gray)
    label(484, 38, "Mean test loss", 21, ink, 700)
    label(484, 62, "Bits per byte  /  lower is better", 14, gray)
    seconds = max(s["hit_seconds"] for s in data.values())
    loss = max(
        max(
            s["full_test"],
            s["count_test"],
            *(t["bpb"] for t in s["controls"]["test"].values()),
        )
        for s in data.values()
    )
    for i, (key, s) in enumerate(data.items()):
        y = 105 + i * 168
        box(21, y - 25, 896, 1, "#d4dfdd")
        label(26, y, "SPLIT " + key.upper(), 13, gray, 700)
        label(484, y, "SPLIT " + key.upper(), 13, gray, 700)
        for j, (name, metric, color) in enumerate(
            [
                ("Baseline to target", "hit_seconds", blue),
                ("Count, all 4 epochs", "count_seconds", green),
            ]
        ):
            row = y + 33 + j * 25
            label(26, row, name)
            bar(
                182,
                row,
                s[metric],
                max(seconds, s["count_seconds"]),
                color,
                f"{s[metric]:.2f} s",
            )
        label(26, y + 97, f"{s['ratio']:.2f}x", 26, green, 700)
        label(118, y + 95, "median paired ratio", 14, gray)
        label(26, y + 122, f"{s['wins']} of 4 pairs passed all four checks.", 14, gray)
        controls = s["controls"]["test"]
        values = [
            ("Full, 12 epochs", s["full_test"], blue),
            ("Count, 4 epochs", s["count_test"], green),
            ("Count, 0 updates", controls["initial"]["bpb"], gray),
            ("Table alone", controls["table"]["bpb"], gray),
        ]
        for j, (name, value, color) in enumerate(values):
            row = y + 33 + j * 28
            label(484, row, name)
            bar(634, row, value, loss, color, f"{value:.4f}")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
