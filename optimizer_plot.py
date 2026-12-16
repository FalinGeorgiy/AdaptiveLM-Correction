"""Small accessible SVG of the fixed-budget optimizer comparison."""

import math


def chart(data, names):
    ink, gray = "#142738", "#536778"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="486" viewBox="0 0 1080 486" role="img" aria-labelledby="title detail">',
        '<title id="title">AdamW and Muon after eight updates</title>',
        '<desc id="detail">Two code splits with two paired seeds each. Bars start at zero and use separate scales by metric. See the report for the underlying data.</desc>',
        '<rect width="1080" height="486" fill="#fafbfc" rx="14"/>',
        '<g font-family="system-ui, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, text, size=16, color=ink, weight=500):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{text}</text>'
        )

    label(30, 40, "What changes after eight updates?", 27, ink, 700)
    label(
        30,
        70,
        "113.85M parameters    /    Tesla T4    /    32,768 training targets    /    2 seeds per split",
        16,
        gray,
    )
    metrics = [
        ("accuracy", "Accuracy ↑", ".2%"),
        ("bpb", "Bits per byte ↓", ".3f"),
        ("seconds", "Fit time ↓", ".2f"),
    ]
    label(30, 113, "Start + optimizer", 16, gray, 600)
    for i, (metric, title, fmt) in enumerate(metrics):
        label(292 + 260 * i, 113, title, 16, gray, 600)
    for j, (part, d) in enumerate(data.items()):
        y = 131 + j * 152
        out.append(f'<path d="M30 {y - 5}H1050" stroke="#c8d6dd"/>')
        label(30, y + 32, part.upper(), 18, ink, 700)
        for k, (arm, row) in enumerate(d["summary"].items()):
            h = y + 32 + 33 * k
            color = "#00695c" if arm.startswith("adaptive") else "#436298"
            label(61, h, names[arm], 16, ink)
            for i, (metric, title, fmt) in enumerate(metrics):
                x = 292 + 260 * i
                limit = max(
                    r[metric] for d0 in data.values() for r in d0["summary"].values()
                )
                width = 151 * row[metric] / max(1, math.ceil(limit * 10) / 10)
                if metric == "accuracy":
                    width = 151 * row[metric] / max(0.5, math.ceil(limit * 10) / 10)
                out.append(
                    f'<rect x="{x}" y="{h - 11}" width="151" height="10" rx="3" fill="#e1e9ee"/>'
                )
                out.append(
                    f'<rect x="{x}" y="{h - 11}" width="{width:.2f}" height="10" rx="3" fill="{color}"/>'
                )
                unit = " s" if metric == "seconds" else ""
                label(x + 161, h, format(row[metric], fmt) + unit, 15, color, 650)
    label(
        30,
        462,
        "Test scores are means. Time includes initialization and validation. Muon uses AdamW outside hidden matrices.",
        15,
        gray,
    )
    return "\n".join(out + ["</g>", "</svg>"])
