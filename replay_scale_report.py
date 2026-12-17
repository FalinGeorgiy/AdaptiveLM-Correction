"""Reconstruct the size screen from logged records, without a training runtime."""

import argparse
import json
import math
from pathlib import Path

from replay_report import check_job
from research import forward, params
from small_report import digest
from stream_report import require

SHAPES = ((96, 12), (768, 16), (1024, 24), (2048, 20))
STREAM = "9df71e42a24c54bbe3fbc0502e5eb089201a69d2830dcda0ec210d1288ccac6c"
SIGNAL = "24d096bb82c0cf1cba20b33aeabe687fb094461ab81742cc13378e79f377d9ca"
ARMS = ("full-eager", "full-graph", "grow-graph", "grow-eager")


def parse_arm(rows, shape, arm):
    key = [list(shape), arm]
    head = next(rows)
    require(
        head[:3] == ["start", *key] and digest(head[3]) and 0 < head[4] < math.inf,
        "Bad start",
    )
    last = head[4]
    grow = arm.startswith("grow")
    segments = []
    times, work = [], []
    metrics = []
    flops = 0
    for step in (48, 96, 144, 192):
        depth = 4 if grow and step <= 96 else shape[1]
        point = next(rows)
        require(point[:5] == ["point", *key, step, depth], "Unexpected step or depth")
        loss, duration, bpb, acc, end = point[5:]
        require(
            0 <= loss < math.inf and 0 <= bpb < math.inf and 0 <= acc <= 1,
            "Invalid score",
        )
        require(0 < duration <= end - last and end < math.inf, "Inconsistent segment")
        flops += 3 * forward(shape[0], depth) * 48 * 128 * 8
        times.append(end)
        work.append(flops / 1e12)
        last = end
        metrics.append((loss, bpb, acc))
        segments.append(duration)
    tail = next(rows)
    require(tail[:3] == ["end", *key], "Missing end")
    sha, updates, fit, total, peak, reserved, captures = tail[3:]
    require(digest(sha) and sha != head[3], "Invalid trained hash")
    require(
        math.isclose(updates, sum(segments), rel_tol=1e-10)
        and last <= fit < total < math.inf,
        "Invalid elapsed times",
    )
    require(
        0 < peak <= reserved
        and captures == int(arm.endswith("graph")) * (1 + int(grow)),
        "Capture or memory mismatch",
    )
    return dict(
        initial=head[3],
        final=sha,
        metrics=metrics,
        times=times,
        work=work,
        segments=segments,
        updates=updates,
        fit=fit,
        total=total,
        peak=peak,
        reserved=reserved,
        bpb=metrics[-1][1],
        acc=metrics[-1][2],
        flops=flops,
    )


def read_job(root, group):
    stem = "scale-" + group
    job = check_job(root, stem)
    require(job["name"] == "adaptive-" + stem, "Job name")
    lines = (root / f"{stem}.log").read_text().strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Incomplete screen"
    )
    rows = (json.loads(x[2:]) for x in lines if x.startswith("S "))
    require(
        next(rows)
        == [
            "config",
            782903,
            STREAM,
            SIGNAL,
            "NVIDIA RTX A6000",
            "2.6.0+cu124",
            "12.4",
            "2.2.2",
        ],
        "Stream, seed or runtime mismatch",
    )
    cases = {}
    for shape in SHAPES[-1:] if group == "large" else SHAPES[:-1]:
        info = next(rows)
        require(
            info[:3] == ["model", list(shape), params(*shape)]
            and 0 < info[3] < math.inf,
            "Invalid size",
        )
        order = (
            ARMS
            if SHAPES.index(shape) % 2 == 0
            else (ARMS[1], ARMS[0], ARMS[3], ARMS[2])
        )
        arms = {arm: parse_arm(rows, shape, arm) for arm in order}
        require(
            len({x["initial"] for x in arms.values()}) == 1, "Different initial states"
        )
        cases[shape] = arms
    require(next(rows, None) is None, "Extra measurements")
    return cases, job


def evidence(eager, graph):
    exact = sum(a == b for a, b in zip(eager["metrics"], graph["metrics"], strict=True))
    return exact, eager["final"] == graph["final"]


def read_all(root):
    compact, a = read_job(root, "compact")
    large, b = read_job(root, "large")
    return compact | large, a["cost"] + b["cost"]


def render(cases, cost):
    out = [
        "# Execution and delayed depth at four sizes",
        "",
        "**One short development run per configuration.** Each compares 192 updates on 196,608 C/C++ byte predictions from the same seed and stream. A forced jump activates every block after 96 updates. No quality threshold, convergence claim or seed-level inference. The 1B row uses a byte Transformer trained from scratch.",
        "",
        "![Early development BPB by time and training work](scale.svg)",
        "",
        "## CUDA Graphs at the same depth schedule",
        "",
        "| Parameters | Schedule | Eager updates s | Graph updates s | Update ratio | Eager through reload s | Graph through reload s | Reload-inclusive ratio | Matching check triples | Final SHA equal |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for shape, arms in cases.items():
        for name in ("full", "grow"):
            a, b = (arms[f"{name}-{backend}"] for backend in ("eager", "graph"))
            checks, exact = evidence(a, b)
            out.append(
                f"| {params(*shape):,} | {name} | {a['updates']:.3f} | {b['updates']:.3f} | {a['updates'] / b['updates']:.3f}× | {a['total']:.3f} | {b['total']:.3f} | {a['total'] / b['total']:.3f}× | {checks}/4 | {exact} |"
            )
    out.extend(
        [
            "",
            "Each check triple includes mean training loss over 48 updates, development BPB and accuracy. Equality refers to recorded values and the SHA-256 digest of model weights. Time ratios are eager divided by replay, so a ratio below one means replay was slower.",
            "",
            "## Forced growth versus full depth within each backend",
            "",
            "| Parameters | Backend | Update ratio | Through reload ratio | Δ BPB | Δ accuracy (pp) | Both scores at least as good at step 192 |",
            "|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for shape, arms in cases.items():
        for backend in ("eager", "graph"):
            a, b = (arms[f"{name}-{backend}"] for name in ("full", "grow"))
            out.append(
                f"| {params(*shape):,} | {backend} | {a['updates'] / b['updates']:.3f}× | {a['total'] / b['total']:.3f}× | {b['bpb'] - a['bpb']:+.6f} | {100 * (b['acc'] - a['acc']):+.3f} | {b['bpb'] <= a['bpb'] and b['acc'] >= a['acc']} |"
            )
    out.extend(
        [
            "",
            "Time ratios are full divided by growth. Score differences are growth minus full on 8,192 development predictions. Negative BPB and positive accuracy differences favor growth. A better score here only describes an early training point. A constant four-block arm, independently tuned full initialization, longer horizons and paired seeds are needed to attribute a gain to activation.",
            "",
            "## Measurements in execution order",
            "",
            "| Width × depth | Arm | Active at start | Est. training TFLOP | Updates s | Fit s | Through reload s | Peak GiB | Reserved GiB | Final BPB | Accuracy |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (width, depth), arms in cases.items():
        for name, x in arms.items():
            n = params(width, 4 if name.startswith("grow") else depth)
            out.append(
                f"| {width} × {depth} | {name} | {n:,} | {x['flops'] / 1e12:.2f} | {x['updates']:.3f} | {x['fit']:.3f} | {x['total']:.3f} | {x['peak'] / 2**30:.3f} | {x['reserved'] / 2**30:.3f} | {x['bpb']:.6f} | {100 * x['acc']:.3f}% |"
            )
    out.extend(
        [
            "",
            "Updates include capture, warm steps, transitions and the activation check. Fit also includes model copy, initialization fingerprint, validation and optimizer checks. Through reload adds final hashing, checkpoint I/O and rescoring. Shared startup, downloads, warm-up and CPU base construction are excluded. Peak PyTorch allocation and reservation are measured before export. Growth retains all weights and ultimately trains every block.",
            "",
            "Dense training FLOPs use three times estimated forward work per prediction, summed at the actual depth. For width w and depth d this uses d(24w² + 4·128w) + 512w forward FLOPs. Attention is counted on the full square. This approximation excludes validation, optimizer work, activation checks and I/O.",
            "",
            "Cold starts, filesystem timing, changes in attention kernels and host scheduling can dominate these small budgets. Backend order alternates by shape. Full depth always precedes growth. Two allocations share the same device class but may have different performance.",
            "",
            f"Service cost USD {cost:.6f} before promotions. [Protocol](../../replay_scale.md) · [Code](../../replay_scale.py) · [Three smaller models](scale-compact.log) · [1B](scale-large.log) · [Compact job](scale-compact.json) · [Large job](scale-large.json)",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(render(*read_all(ap.parse_args().root)))
