"""Generate an accessible chart from the same paired summaries as the report."""

import math
from html import escape

from growth_design import ARMS

LABELS = {
    "wide": "Full width",
    "wide-auto": "Full width + auto",
    "grow": "Grow",
    "grow-auto": "Grow + auto",
}


def chart(result):
    ink = "#132d3d"
    muted = "#486174"
    colors = ["#426795", "#7195bc", "#006553", "#249987"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="664" viewBox="0 0 1080 664" role="img" aria-labelledby="title description">',
        '<title id="title">Eight updates to a 113.85M-parameter checkpoint</title>',
        '<desc id="description">Fit times on a shared zero-based scale, mean test bits per byte and next-byte accuracy on three splits. Two paired seeds per split. Timings include the statistical fit, calibration, expansion and validation.</desc>',
        '<rect width="1080" height="664" fill="#f8fafc" rx="14"/>',
        '<g font-family="system-ui, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, label, size=17, fill=ink, weight=500, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}">{escape(label)}</text>'
        )

    text(32, 44, "Eight updates to a 113.85M-parameter checkpoint", 29, ink, 700)
    text(
        32,
        77,
        f"{result['hardware']}   /   32,768 training targets   /   Two seeds per split   /   AdamW",
        17,
        muted,
    )
    text(32, 124, "Data", 15, muted, 650)
    text(194, 124, "Schedule", 15, muted, 650)
    text(405, 124, "Median time to fit", 15, muted, 650)
    text(885, 124, "Test BPB ↓", 15, muted, 650, "end")
    text(1046, 124, "Accuracy ↑", 15, muted, 650, "end")
    scale = math.ceil(
        max(
            r["seconds"]
            for s in result["splits"].values()
            for r in s["summary"].values()
        )
    )
    for i, (part, d) in enumerate(result["splits"].items()):
        y = 140 + i * 149
        out.append(f'<path d="M32 {y}H1048" stroke="#cdd8e1"/>')
        text(32, y + 33, "Split " + part.upper(), 19, ink, 700)
        text(32, y + 60, "zlib + GoogleTest" if part == "c" else "Lua + fmt", 15, muted)
        for k, arm in enumerate(ARMS):
            r = d["summary"][arm]
            h = y + 33 + 32 * k
            text(194, h, LABELS[arm], 17, ink, 600 if k == 2 else 450)
            w = 290 * r["seconds"] / scale
            out.append(
                f'<rect x="405" y="{h - 13}" width="290" height="13" rx="3" fill="#e1e9ef"/>'
            )
            out.append(
                f'<rect x="405" y="{h - 13}" width="{w:.3f}" height="13" rx="3" fill="{colors[k]}"/>'
            )
            text(777, h, f"{r['seconds']:.2f} s", 16, ink, 600, "end")
            text(885, h, f"{r['bpb']:.4f}", 16, ink, 600, "end")
            text(1046, h, f"{r['accuracy']:.2%}", 16, ink, 600, "end")
    text(
        32,
        618,
        "Grow uses seven compact updates and one full-width update. Auto estimates a rate at each size.",
        16,
        muted,
    )
    text(
        32,
        643,
        "Times include initialization, growth and validation. Test scores are means.",
        16,
        muted,
    )
    return "\n".join(out + ["</g>", "</svg>"])
