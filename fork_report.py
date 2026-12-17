"""Audit each branch, keeping repeated validation scores within the same seed."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from stream_report import require, valid_score

REVISION = "5701b77191a8d61e9ea31de97f244e01e720576b"
ARMS = ("grow", "four", "ramp")


def check(meta, runs):
    require(meta["seed"] == 638129 and meta["order"] == list(ARMS), "Unexpected design")
    require(set(runs) == {"prefix", *ARMS}, "Expected one prefix and three arms")
    prefix = runs["prefix"]
    require(len(prefix["state"]) == 64, "Missing optimizer fingerprint")
    for name, r in runs.items():
        first, last = (128, 3072) if name == "prefix" else (3200, 4096)
        require(
            len(r["final"]) == 64 and r["overflows"] >= 0 and "test" not in r,
            "Invalid record",
        )
        require(
            [v["step"] for v in r["curve"]] == list(range(first, last + 1, 128)),
            "Incomplete trajectory",
        )
        previous = 0
        for v in r["curve"]:
            require(
                valid_score(v, 65536) and previous < v["elapsed_s"] < math.inf,
                "Invalid validation",
            )
            previous = v["elapsed_s"]
    anchor = prefix["curve"][-1]
    for name in ARMS:
        r = runs[name]
        require(
            r["initial"] == prefix["final"] and r["state"] == prefix["state"],
            "Branch state mismatch",
        )
        require(
            all(r["start"][k] == anchor[k] for k in ("tokens", "accuracy", "bpb")),
            "Branch validation mismatch",
        )
    require(len({runs[k]["final"] for k in ARMS}) == 3, "Duplicate outcomes")


def rules(runs):
    early = runs["ramp"]["curve"][0]["bpb"]
    transition = (
        early <= runs["prefix"]["curve"][-1]["bpb"]
        and early < runs["grow"]["curve"][0]["bpb"]
    )
    end = runs["ramp"]["curve"][-1]
    quality = all(
        end["bpb"] <= r["bpb"] and end["accuracy"] >= r["accuracy"]
        for r in (runs[k]["curve"][-1] for k in ("grow", "four"))
    )
    return transition, quality


def verify(meta, data, download):
    import numpy as np

    from depth_data import larger
    from stream_data import sha

    arrays, _ = larger(data, download)
    rows = arrays["train"]
    order = np.random.default_rng(meta["seed"]).permutation(len(rows))
    require(
        meta["batches"] == sha(rows[order].tobytes())
        and meta["valid"] == sha(arrays["valid"].tobytes()),
        "Different training stream or validation",
    )
    expected = {
        "depth_fork.py",
        "fork_protocol.md",
        "stream_plan.py",
        "stream_model.py",
        "stream_bench.py",
        "depth_data.py",
        "stream_data.py",
    }
    require(meta["sources"].keys() == expected, "Incomplete provenance")
    for name, digest in meta["sources"].items():
        body = subprocess.check_output(
            ["git", "show", REVISION + ":" + name], cwd=Path(__file__).parent
        )
        require(digest == sha(body), "Different source at pinned revision")


def render(meta, runs):
    first, final = rules(runs)
    anchor = runs["prefix"]["curve"][-1]
    print("# How much should new blocks move?\n")
    print(
        f"**Transition check {'passed' if first else 'failed'}. Endpoint check {'passed' if final else 'failed'}.** "
        "The transition requires ramp BPB at step 3,200 to improve on immediate activation and stay at or below the common starting loss. The endpoint requires no worse validation BPB or accuracy than either alternative at 4,096.\n"
    )
    print(
        f"One fresh seed ({meta['seed']}) on a {meta['hardware']} used the same curl and Abseil split. All three continuations start from a single 113.85M state at step 3,072 ({anchor['bpb']:.6f} validation BPB, {anchor['accuracy']:.3%} accuracy). They share the same AdamW moments, step counters, loss scaler and remaining 1,024 batches. Fingerprints and starting validation scores matched.\n"
    )
    print(
        "Grow uses the usual learning rate from the first update with all 16 blocks. Four trains only the first four blocks throughout. Ramp trains all 16 with a 128-update linear warm-up to 1/√12 of the base rate for the 12 new blocks. This changes their weight decay step as well.\n"
    )
    print(
        "| Continuation | BPB at 3,200 | Change from 3,072 | Final BPB | Final accuracy | Tail seconds | Overflow retries |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in ARMS:
        c = runs[name]["curve"]
        print(
            f"| {name} | {c[0]['bpb']:.6f} | {c[0]['bpb'] - anchor['bpb']:+.6f} | {c[-1]['bpb']:.6f} | {c[-1]['accuracy']:.3%} | {c[-1]['elapsed_s']:.2f} | {runs[name]['overflows']} |"
        )
    print(
        "\n![Validation BPB by step and elapsed seconds from a shared state](comparison.svg)"
    )
    print("\n## Validation bits per byte by update\n")
    print("| Update | Grow | Four | Ramp | Ramp minus four |")
    print("|---:|---:|---:|---:|---:|")
    for a, b, c in zip(*(runs[name]["curve"] for name in ARMS), strict=True):
        print(
            f"| {a['step']:,} | {a['bpb']:.6f} | {b['bpb']:.6f} | {c['bpb']:.6f} | {c['bpb'] - b['bpb']:+.6f} |"
        )
    print(
        "\nLower BPB is better. These are eight repeated observations on one shared prefix. The fixed run order was grow, four, ramp. Tail time includes training and validation only, excluding the common prefix, cloning, state checks and saving. This is a validation-only development study. It provides no independent test scores, seed interval or end-to-end speed estimate.\n"
    )
    print(
        "[Protocol](../../fork_protocol.md) · [Raw records](runs/) · [Environment](manifest.json) · [Training and checks](../../BENCHMARKS.md)"
    )


def chart(runs):
    anchor = runs["prefix"]["curve"][-1]
    series = [[dict(anchor, elapsed_s=0.0), *runs[k]["curve"]] for k in ARMS]
    scores = [x["bpb"] for curve in series for x in curve]
    low = math.floor(min(scores) * 50 - 0.2) / 50
    high = math.ceil(max(scores) * 50 + 0.2) / 50
    seconds = math.ceil(max(x[-1]["elapsed_s"] for x in series) / 20) * 20
    colors = ["#9B471D", "#234C9C", "#007866"]
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="450" viewBox="0 0 1100 450" role="img" aria-labelledby="title">'
    )
    print(
        '<title id="title">Validation loss from the shared state by update and by elapsed seconds</title>'
    )
    print(
        '<rect width="1100" height="450" rx="14" fill="#F8FAFC"/><g font-family="Arial, Helvetica, sans-serif">'
    )

    def label(x, y, s, size=14, color="#25364E", weight=400, anchor="start"):
        print(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    def y(v):
        return 350 - 222 * (v - low) / (high - low)

    label(30, 40, "Three paths from the same weights", 24, weight=700)
    label(30, 68, "Validation bits per byte  /  lower is better", 15)
    for i, name in enumerate(("All at once", "Four only", "Gentle ramp")):
        x = 625 + 150 * i
        print(f'<circle cx="{x}" cy="44" r="5" fill="{colors[i]}"/>')
        label(x + 12, 49, name, 15, colors[i], 700)
    for side, left in enumerate((76, 617)):
        label(
            left,
            105,
            ("Update number", "Seconds since branching")[side],
            17,
            weight=700,
        )
        for i in range(5):
            v = low + i * (high - low) / 4
            print(f'<path d="M{left} {y(v):.2f}h436" stroke="#D6DEE8"/>')
            label(left - 12, y(v) + 5, f"{v:.3f}", 13, anchor="end")
            label(
                left + 109 * i,
                377,
                str(3072 + 256 * i if not side else seconds * i // 4),
                13,
                anchor="middle",
            )
        for curve, color in zip(series, colors, strict=True):
            pts = [
                (
                    left
                    + 436
                    * (v["elapsed_s"] / seconds if side else (v["step"] - 3072) / 1024),
                    y(v["bpb"]),
                )
                for v in curve
            ]
            line = " ".join(f"{a:.2f},{b:.2f}" for a, b in pts)
            print(
                f'<polyline points="{line}" stroke="{color}" fill="none" stroke-width="2.5" stroke-linejoin="round"/>'
            )
            for a, b in pts:
                print(
                    f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3.6" fill="{color}" stroke="#F8FAFC" stroke-width="0.8"/>'
                )
    label(
        30,
        419,
        "One shared prefix on curl and Abseil. Times cover the last 1,024 updates and validation. Each point is 128 updates apart.",
        15,
    )
    print("</g></svg>")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--svg", action="store_true")
    p.add_argument(
        "--data",
        type=Path,
        help="Also reconstruct the input stream and verify Git history",
    )
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    meta = json.loads((args.root / "manifest.json").read_bytes())
    logs = {
        f.stem: json.loads(f.read_bytes()) for f in (args.root / "runs").glob("*.json")
    }
    check(meta, logs)
    if args.data:
        verify(meta, args.data, args.download)
    if args.svg:
        chart(logs)
    else:
        render(meta, logs)
