"""Reconcile ABBA, isolated attention VJPs and optimizer state records."""

import argparse
import json
import math
from pathlib import Path

from replay_diagnostic import compare
from replay_report import check_job
from replay_scale_report import STREAM
from small_report import digest
from stream_report import require

MODES = ("default", "math", "deterministic")
ORDER = ("eager", "graph", "graph", "eager")


def read_mode(rows, mode):
    require(
        next(rows)
        == ["config", mode, 782903, STREAM, "2.6.0+cu124", "NVIDIA RTX A6000"],
        "Config mismatch",
    )
    probes = {}
    for dim in (24, 192, 256, 512):
        kind, width, kernel, equal, peak = next(rows)
        require(
            kind == "attention"
            and dim == width
            and kernel
            and len(equal) == len(peak) == 4,
            "Bad isolated trial",
        )
        for (f, b), diff in zip(equal, peak, strict=True):
            require(
                isinstance(f, bool)
                and isinstance(b, bool)
                and 0 <= diff < math.inf
                and (diff == 0) == b,
                "Bad gradient check",
            )
        probes[dim] = dict(
            kernel=kernel,
            forward=sum(x[0] for x in equal),
            gradient=sum(x[1] for x in equal),
            peak=max(peak),
        )
    trials = []
    for arm in ORDER:
        tag, r = next(rows)
        require(
            tag == "trial" and arm == r["arm"] and r["captures"] == int(arm == "graph"),
            "Wrong trial",
        )
        require(
            all(digest(r[k]) for k in ("initial", "step8", "step48"))
            and len({r["initial"], r["step8"], r["step48"]}) == 3,
            "Invalid weights",
        )
        require(
            [v[0] for v in r["checks"]] == [1, 8, 9, 48]
            and len(r["rng"]) == 2
            and all(isinstance(t, bool) for t in r["rng"]),
            "Incomplete probes",
        )
        for i, *counts in r["checks"]:
            require(
                len(counts) == 3
                and all(isinstance(x, int) and 0 <= x <= 256 for x in counts),
                "Wrong tensor counts",
            )
            if not trials:
                require(counts == [0, 0, 0], "Self mismatch")
            elif i in (8, 48):
                key = f"step{i}"
                require(
                    (counts[0] == 0) == (trials[0][key] == r[key]),
                    "Fingerprint and weight comparison disagree",
                )
        trials.append(r)
    require(next(rows) == ["done", mode], "Incomplete mode")
    return dict(attention=probes, trials=trials, pairs=compare(trials))


def read(root):
    job = check_job(root, "audit303")
    require(job["name"] == "adaptive-abba303", "Wrong job")
    lines = (root / "audit303.log").read_text().strip().splitlines()
    require(
        lines[-1] == "SMALL_OK" and lines.count("SMALL_OK") == 1, "Missing completion"
    )
    rows = (json.loads(line[2:]) for line in lines if line.startswith("A "))
    data = {mode: read_mode(rows, mode) for mode in MODES}
    require(
        next(rows, None) is None
        and len({d["trials"][0]["initial"] for d in data.values()}) == 1,
        "Duplicate records or differing starts",
    )
    require(
        data["default"]["trials"][0]["initial"]
        == "cc1c433c7155bc9f23aed8c2f512aeda795b979acc445481cd4465d45d7b31e2",
        "Different 303M starting model from the original screen",
    )
    return data, job


def render(data, job):
    out = [
        "# Repeatability at 303M",
        "",
        "Each condition starts a new process. Runs A through D use eager, graph, graph, eager with the same model seed, initial weight hash, 48 batches, LR schedule and fused AdamW. The first eight updates always run eagerly. Graph capture starts at update nine. This experiment is instrumented for correctness. Do not compare its durations.",
        "",
        "| Mode | Pair | Same weights at 8 | Same weights at 48 | First unequal recorded loss |",
        "|---|---|---|---|---:|",
    ]
    for mode, d in data.items():
        for r in d["pairs"]:
            a, b = r["pair"]
            out.append(
                f"| {mode} | {'ABCD'[a]}–{'ABCD'[b]} | {r['before_capture_equal']} | {r['final_equal']} | {r['first_loss_difference'] or 'none'} |"
            )
    out += [
        "",
        "A–D and B–C measure repeatability within each backend. A–B and D–C change execution mode. A difference at update eight precedes capture. Loss agreement alone cannot guarantee identical state.",
        "",
        "## Direct comparison with the first eager run of each mode",
        "",
        "Cells count unequal tensors for weights / first moment / second moment. Each run also checks all AdamW update counters, the device learning rate and every static batch used after capture. RNG columns report whether CPU and CUDA generator states stayed unchanged over training.",
        "",
        "| Mode | Arm | Step 1 | Step 8 | Step 9 | Step 48 | CPU RNG | GPU RNG |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, d in data.items():
        for name, r in zip("ABCD", d["trials"], strict=True):
            cells = ["/".join(map(str, v[1:])) for v in r["checks"]]
            out.append(
                f"| {mode} | {name} | "
                + " | ".join(cells + list(map(str, r["rng"])))
                + " |"
            )
    out += [
        "",
        "## Isolated attention with fixed inputs",
        "",
        "No model, optimizer or graph replay in this probe. Repeat one causal BF16 attention forward and vector-Jacobian product five times with identical tensors, QKV strides, upstream gradient and four heads. Count exact matches to the first result. Each head dimension is an isolated shape check, not a model training run.",
        "",
        "| Mode | Head dimension | Autograd node | Forward matches | Gradient matches | Max absolute gradient difference |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for mode, d in data.items():
        for k, r in d["attention"].items():
            out.append(
                f"| {mode} | {k} | {r['kernel']} | {r['forward']}/4 | {r['gradient']}/4 | {r['peak']:.7g} |"
            )
    out += [
        "",
        "Math forces the math SDPA implementation only. Deterministic requests deterministic algorithms with the cuBLAS workspace setting and leaves attention dispatch enabled. These are separate conditions. No 1B model was rerun. One input and seed cannot establish general determinism or prove absence of all graph bugs.",
        "",
        f"Service cost USD {job['cost']:.6f}. [Code](../../attention_audit.py) · [Raw records](audit303.log) · [Job](audit303.json)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(render(*read(ap.parse_args().root)))
