"""Reproduce the registered automatic-depth comparisons with standard Python."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import auto_plan as p
from research import params
from stream_report import require, valid_score

REVISION = "1945ede39b098473e7fc14e7caa5f6fba33e94b1"
SOURCES = {
    "auto_train.py",
    "auto_plan.py",
    "auto_data.py",
    "auto_protocol.md",
    "stream_model.py",
    "stream_data.py",
    "stream_bench.py",
    "stream_plan.py",
}
ARMS = ("full", "auto", "four")


def expected_short(arm, curve):
    if arm == "auto":
        # The final grid point cannot affect a completed schedule.
        return p.switch_at(curve[:-1]) or p.STEPS
    return 0 if arm == "full" else p.STEPS


def verify(meta, runs):
    size = meta["size"]
    shape = p.SHAPES[size]
    width, depth = shape
    order = p.ORDER if size == "114M" else p.ORDER[::-1]
    require(
        tuple(meta["shape"]) == shape and tuple(meta["order"]) == order, "Wrong design"
    )
    require(
        meta["hashes"].keys() == {"train", "watch", "signal", "test"}
        and meta["sources"].keys() == SOURCES,
        "Missing provenance",
    )
    require(set(runs) == set(ARMS), "Incomplete triplet")
    for name, r in runs.items():
        n = params(width, depth)
        require(
            r["arm"] == name and r["seed"] == meta["seed"] and r["parameters"] == n,
            "Different arm, size or seed",
        )
        require(
            r["checkpoint_bytes"] >= 4 * n
            and r["peak"] >= 4 * n
            and len(r["final"]) == 64
            and r["overflows"] >= 0,
            "Incomplete state",
        )
        require(
            0 < r["fit_s"] <= r["write_s"] < r["total_s"] < math.inf, "Timer mismatch"
        )
        require(valid_score(r["test"], 262144), "Invalid test")
        c = r["curve"]
        require(
            [v["step"] for v in c] == list(range(0, p.STEPS + 1, p.CHECK)),
            "Incomplete grid",
        )
        require(
            r["short"] == expected_short(name, c), "Activation does not follow signal"
        )
        elapsed = 0
        for row in c:
            t = row["step"]
            require(
                row["active"] == (p.SHORT if t <= r["short"] else depth),
                "Incorrect active depth",
            )
            require(elapsed < row["elapsed_s"] <= r["fit_s"], "Invalid timestamp")
            elapsed = row["elapsed_s"]
            require(
                valid_score(row["watch"], 65536) and valid_score(row["signal"], 32768),
                "Invalid validation",
            )
            require(
                (t == 0 and row["train_nll"] is None)
                or (t > 0 and 0 <= row["train_nll"] < math.inf),
                "Invalid training loss",
            )
        require(
            r["initial"] == runs["full"]["initial"]
            and len(r["initial"]) == 64
            and all(
                c[0][k] == runs["full"]["curve"][0][k] for k in ("watch", "signal")
            ),
            "Different starts",
        )


def load(root):
    meta = json.loads((root / "manifest.json").read_bytes())
    runs = {f.stem: json.loads(f.read_bytes()) for f in (root / "runs").glob("*.json")}
    verify(meta, runs)
    return meta, runs


def check_inputs(meta, data, download):
    from auto_data import inputs

    arrays, info = inputs(data, download, meta["seed"])
    require(
        all(meta[k] == v for k, v in info.items()),
        "Different file selection or batch stream",
    )
    require(
        len({bytes(row) for values in arrays.values() for row in values})
        == sum(map(len, arrays.values())),
        "Duplicate rows",
    )
    for name in SOURCES:
        record = subprocess.check_output(
            ["git", "show", REVISION + ":" + name], cwd=Path(__file__).parent
        )
        require(
            meta["sources"][name] == hashlib.sha256(record).hexdigest(),
            f"Wrong source {name}",
        )


def quality(candidate, control):
    return all(
        x["bpb"] <= y["bpb"] and x["accuracy"] >= y["accuracy"]
        for x, y in (
            (candidate["test"], control["test"]),
            (candidate["curve"][-1]["watch"], control["curve"][-1]["watch"]),
        )
    )


def wins(candidate, control):
    return (
        candidate["short"] < p.STEPS
        and candidate["total_s"] < control["total_s"]
        and quality(candidate, control)
    )


def first(run, depth, target=p.TARGET):
    return next(
        (
            v
            for v in run["curve"]
            if v["active"] >= depth and v["watch"]["bpb"] <= target
        ),
        None,
    )


def display_hit(row):
    return f"{row['step']:,} / {row['elapsed_s']:.2f} s" if row else "miss"


def compute(width, depth, short):
    return (
        6
        * p.BATCH
        * 128
        * (params(width, p.SHORT) * short + params(width, depth) * (p.STEPS - short))
        / 1e12
    )


def export(runs):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "arm",
            "step",
            "elapsed_s",
            "active_blocks",
            "mean_train_nll",
            "signal_bpb",
            "watch_bpb",
            "watch_accuracy",
        ]
    )
    for arm in ARMS:
        for v in runs[arm]["curve"]:
            w.writerow(
                [
                    arm,
                    v["step"],
                    v["elapsed_s"],
                    v["active"],
                    v["train_nll"],
                    v["signal"]["bpb"],
                    v["watch"]["bpb"],
                    v["watch"]["accuracy"],
                ]
            )


def render(meta, runs):
    full, auto, four = [runs[k] for k in ARMS]
    width, depth = meta["shape"]
    print(f"# Online depth selection at {meta['size']} on Git and RocksDB\n")
    print(
        f"**Auto vs full {'passed' if wins(auto, full) else 'failed'}. Auto vs four {'passed' if wins(auto, four) else 'failed'}.** "
        "Each check requires that auto reaches full depth, finishes sooner through reload, and has no higher BPB or lower accuracy on either watch or test. These are endpoint comparisons on one seed.\n"
    )
    print(
        f"The runs used {full['parameters']:,} resident parameters and {params(width, p.SHORT):,} active in the short phase. Seed {meta['seed']}, execution order {' → '.join(meta['order'])}. "
        f"{meta['hardware']}, PyTorch {meta['torch']}, CUDA {meta['cuda']}, Python {meta['python']} and NumPy {meta['numpy']}. "
        "Each arm used identical starting weights and 8,388,608 next-byte targets in the same order. Only signal BPB can change the schedule. Watch and test files are separate.\n"
    )
    print("## Endpoints\n")
    print(
        "| Arm | Updates at four | At full depth | Fit s | Through write s | Through reload s | Watch BPB | Watch accuracy | Test BPB | Test accuracy |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        r = runs[arm]
        v = r["curve"][-1]["watch"]
        print(
            f"| {arm} | {r['short']:,} | {p.STEPS - r['short']:,} | {r['fit_s']:.2f} | {r['write_s']:.2f} | {r['total_s']:.2f} | {v['bpb']:.6f} | {v['accuracy']:.3%} | {r['test']['bpb']:.6f} | {r['test']['accuracy']:.3%} |"
        )
    print(
        "\nFit includes setup, training and 33 rounds of two validations at full depth. Through reload also covers counters, fingerprints, saving, reloading and verifying watch scores. Common data preparation, warm-up, metric export and the final test are outside these timers. Checkpoints contain model weights only.\n"
    )
    print(
        "| Candidate vs control | Speed ratio | Time saved | GPU seconds saved | Test BPB change | Accuracy change (pp) |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for candidate, control in ((auto, full), (auto, four), (full, four)):
        x, y = candidate["total_s"], control["total_s"]
        print(
            f"| {candidate['arm']} vs {control['arm']} | {y / x:.3f}× | {1 - x / y:+.2%} | {y - x:+.2f} | {candidate['test']['bpb'] - control['test']['bpb']:+.6f} | {100 * (candidate['test']['accuracy'] - control['test']['accuracy']):+.3f} |"
        )
    print("\n## Did four blocks run out of capacity?\n")
    t = auto["short"]
    if t < p.STEPS:
        i = t // p.CHECK
        c = auto["curve"]
        gains = [
            c[j - p.HISTORY // p.CHECK]["signal"]["bpb"] - c[j]["signal"]["bpb"]
            for j in (i - 1, i)
        ]
        print(
            f"Auto enabled {depth - p.SHORT} blocks after step {t:,}. Trailing 1,024-step gains in signal BPB were {gains[0]:.6f} and {gains[1]:.6f}, both below 0.10. "
            f"Watch BPB went from {c[i]['watch']['bpb']:.6f} at activation to {c[i + 1]['watch']['bpb']:.6f} at the first subsequent check.\n"
        )
    else:
        print(
            "Auto stayed at four blocks for all updates. No full-size acceleration claim is possible.\n"
        )
    print(
        "A crossover requires three consecutive checks with a lead of at least 0.005 watch BPB and no lower accuracy at equal steps. We show the first check in that sequence. For auto only checks after activation can count.\n"
    )
    print(
        "| Compared with four | Crossover step | Lead held to end | Final test BPB and accuracy no worse |"
    )
    print("|---|---:|---|---|")
    for run in (full, auto):
        c = run["curve"]
        d = four["curve"]
        hit = p.crossing(c, d, run["short"])
        held = all(
            y["watch"]["bpb"] - x["watch"]["bpb"] >= p.MARGIN
            and x["watch"]["accuracy"] >= y["watch"]["accuracy"]
            for x, y in zip(c, d, strict=True)
            if hit and x["step"] >= hit
        )
        a, b = run["test"], four["test"]
        print(
            f"| {run['arm']} | {hit if hit else 'miss'} | {('yes' if held else 'no') if hit else '—'} | {'yes' if a['bpb'] <= b['bpb'] and a['accuracy'] >= b['accuracy'] else 'no'} |"
        )
    print(
        f"\nFour-block watch BPB improvement over the last 1,024 updates was {four['curve'][-5]['watch']['bpb'] - four['curve'][-1]['watch']['bpb']:+.6f}. The common learning rate starts decaying after step 6,144. Falling gains alone cannot identify a capacity limit.\n"
    )
    print(
        "![Watch loss by seconds and by update, with differences against four](comparison.svg)\n"
    )
    print("## First watch BPB at or below 1.80 and resources\n")
    print(
        "| Arm | Any active depth, step / time | Full active depth, step / time | Peak allocated GiB | Weight file bytes | Training TFLOP estimate | Retries |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        r = runs[arm]
        print(
            f"| {arm} | {display_hit(first(r, p.SHORT))} | {display_hit(first(r, depth))} | {r['peak'] / 2**30:.2f} | {r['checkpoint_bytes']:,} | {compute(width, depth, r['short']):,.1f} | {r['overflows']} |"
        )
    print(
        "\nFirst hits use the 256-step grid and exclude subsequent saving. The 6ND estimate uses the active parameter count at each step. It excludes validation, attention score products, retries and optimizer cost. Peak memory is measured during fit. GPU seconds are wall time on one device, including host and I/O delays.\n"
    )
    print(
        "Repeated checks on one trajectory cannot give a seed interval. Run order, shared hardware load and I/O caches can affect the measurements. The task measures byte prediction on code with 128 positions. No experiment here establishes convergence, program correctness or an effect on billion-parameter models.\n"
    )
    print(
        "[Protocol](../../auto_protocol.md) · [Raw logs](runs/) · [Environment](manifest.json) · [Grid CSV](curve.csv) · [Reproduction](../../BENCHMARKS.md)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--download", action="store_true")
    fmt = parser.add_mutually_exclusive_group()
    fmt.add_argument("--csv", action="store_true")
    fmt.add_argument("--svg", action="store_true")
    args = parser.parse_args()
    meta, runs = load(args.root)
    if args.data:
        check_inputs(meta, args.data, args.download)
    if args.csv:
        export(runs)
    elif args.svg:
        from auto_chart import draw

        draw(meta, runs)
    else:
        render(meta, runs)
