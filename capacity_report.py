"""Audit the compact depth search, simultaneous crossings and paired outcomes."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import mean

import capacity_plan as p
from research import interval, params
from stream_report import require, valid_score

REVISION = "5119640a50e777e568b15be5d880a954a3718341"
SOURCES = {
    "capacity_plan.py",
    "capacity_data.py",
    "capacity_train.py",
    "capacity_protocol.md",
    "stream_data.py",
    "model.py",
    "train.py",
    "correction.py",
}


def audit(r, seed, d, choice, tuning):
    n = p.TUNE if tuning else p.STEPS
    require(
        (r["seed"], r["depth"], r["recipe"]) == (seed, d, choice),
        "Unregistered training recipe",
    )
    require(
        r["parameters"] == params(p.WIDTH, d)
        and len(r["initial"]) == len(r["order"]) == 64,
        "Mismatched size or fingerprint",
    )
    require(
        [v["step"] for v in r["curve"]] == list(range(p.CHECK, n + 1, p.CHECK)),
        "Incomplete measurement grid",
    )
    last = 0
    for v in r["curve"]:
        require(
            valid_score(v, 65536) and last < v["elapsed_s"] <= r["fit_s"] < math.inf,
            "Invalid watch record",
        )
        last = v["elapsed_s"]
    if tuning:
        require("test" not in r and seed == p.DEV_SEED, "Test during tuning")
    else:
        require(
            valid_score(r["test"], 262144)
            and r["fit_s"] < r["total_s"] < math.inf
            and len(r["final"]) == 64
            and r["file_bytes"] >= 4 * r["parameters"],
            "Invalid checkpoint or test",
        )


def select(grid):
    require(len(grid) == len(p.GRID) * len(p.DEPTHS), "Unbalanced search")
    for j, r in enumerate(grid):
        i = j // 2
        audit(r, p.DEV_SEED, p.order(i)[j % 2], i, True)
        require(r["order"] == grid[0]["order"], "Different tuning rows")
    return {
        d: min((r["curve"][-1]["bpb"], r["recipe"]) for r in grid if r["depth"] == d)[1]
        for d in p.DEPTHS
    }


def load(root):
    meta = json.loads((root / "manifest.json").read_bytes())
    require(meta["sources"].keys() == SOURCES, "Missing provenance")
    grid = json.loads((root / "grid.json").read_bytes())
    best = select(grid)
    runs = {f.stem: json.loads(f.read_bytes()) for f in (root / "runs").glob("*.json")}
    require(
        runs.keys() == {f"{s}-{d}" for s in p.SEEDS for d in p.DEPTHS},
        "Incomplete confirmation",
    )
    pairs = []
    for seed in p.SEEDS:
        pair = [runs[f"{seed}-{d}"] for d in p.DEPTHS]
        for r, d in zip(pair, p.DEPTHS, strict=True):
            audit(r, seed, d, best[d], False)
        require(pair[0]["order"] == pair[1]["order"], "Different training order")
        pairs.append(pair)
    require(
        len({a["order"] for a, _ in pairs}) == len(p.SEEDS), "Duplicate permutation"
    )
    return meta, grid, pairs


def verify(meta, grid, pairs, root, download):
    from capacity_data import data, permute
    from stream_data import sha

    arrays, info = data(root, download)
    require(all(meta[k] == v for k, v in info.items()), "Different partition")
    require(
        len({bytes(row) for values in arrays.values() for row in values})
        == sum(map(len, arrays.values())),
        "Duplicate rows",
    )
    rows = arrays["train"]
    require(
        sha(permute(rows, p.DEV_SEED)[: p.TUNE * p.BATCH].tobytes())
        == grid[0]["order"],
        "Different tuning order",
    )
    for seed, (a, b) in zip(p.SEEDS, pairs, strict=True):
        require(
            a["order"] == b["order"] == sha(permute(rows, seed).tobytes()),
            "Different input batches",
        )
    for name in SOURCES:
        record = subprocess.check_output(
            ["git", "show", REVISION + ":" + name], cwd=Path(__file__).parent
        )
        require(
            meta["sources"][name] == hashlib.sha256(record).hexdigest(),
            "Different training source",
        )


def crossing(pairs):
    hits = []
    steps = [v["step"] for v in pairs[0][0]["curve"]]
    for j in range(len(steps)):
        hits.append(
            all(
                a["curve"][j]["bpb"] - b["curve"][j]["bpb"] >= 0.005
                and b["curve"][j]["accuracy"] >= a["curve"][j]["accuracy"]
                for a, b in pairs
            )
        )
    for i in range(len(steps) - 2):
        if all(hits[i : i + 3]):
            return steps[i], [
                s
                for s, hit in zip(steps[i + 3 :], hits[i + 3 :], strict=True)
                if not hit
            ]
    return None, []


def first_hit(r):
    point = next((v for v in r["curve"] if v["bpb"] <= p.TARGET), None)
    return f"{point['step']:,} / {point['elapsed_s']:.2f} s" if point else "miss"


def budget(r):
    point = next((v for v in reversed(r["curve"]) if v["elapsed_s"] <= p.LIMIT), None)
    return f"{point['bpb']:.5f} ({point['step']:,})" if point else "miss"


def effects(pairs):
    return {
        "Test BPB": interval([b["test"]["bpb"] - a["test"]["bpb"] for a, b in pairs]),
        "Test accuracy (pp)": interval(
            [100 * (b["test"]["accuracy"] - a["test"]["accuracy"]) for a, b in pairs]
        ),
        "Through reload (s)": interval([b["total_s"] - a["total_s"] for a, b in pairs]),
        "Time ratio (8 / 4)": interval(
            [math.log(b["total_s"] / a["total_s"]) for a, b in pairs], log=True
        ),
    }


def render(meta, grid, pairs):
    stats = effects(pairs)
    passed = (
        stats["Test BPB"]["t_high"] < 0 and stats["Test accuracy (pp)"]["t_low"] >= 0
    )
    when, breaks = crossing(pairs)
    print("# When do eight physical blocks outperform four?\n")
    print(
        f"**Watch crossover {'at update ' + format(when, ',') if when else 'not observed'}. Test interval check {'passed' if passed else 'failed'}.** "
        "The first check needs three successive measurements at which eight leads by at least 0.005 watch BPB with no lower accuracy in every pair. The test check requires a negative upper paired t limit for BPB change and a nonnegative lower limit for accuracy change.\n"
    )
    if when:
        print(
            "Subsequent checks that broke the lead occurred at "
            + ", ".join(map(str, breaks))
            + ".\n"
            if breaks
            else "The registered lead held at every later check.\n"
        )
    print(
        f"These separate width-64 models trained on {meta['hardware']} with MLX {meta['mlx']} and NumPy {meta['numpy']}. The smaller model physically contains four blocks. Each fit used 12,288 updates over 12,582,912 byte targets from CPython and Apache Arrow. Paired seeds share input order. The different shapes use ordinary random initialization with independently selected recipes. These results cannot estimate the benefit of automatic activation on a T4.\n"
    )
    print("## Confirmation means\n")
    print(
        "| Blocks | Parameters | Targets per parameter | Fit s | Through reload s | Peak MiB | Watch BPB | Test BPB | Test accuracy |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group in zip(*pairs, strict=True):
        d = group[0]["depth"]
        n = group[0]["parameters"]
        print(
            f"| {d} | {n:,} | {p.STEPS * p.BATCH * 128 / n:.2f} | {mean(x['fit_s'] for x in group):.2f} | {mean(x['total_s'] for x in group):.2f} | {mean(x['peak'] for x in group) / 2**20:.1f} | {mean(x['curve'][-1]['bpb'] for x in group):.6f} | {mean(x['test']['bpb'] for x in group):.6f} | {mean(x['test']['accuracy'] for x in group):.3%} |"
        )
    print("\n## Paired effects, eight minus four unless a ratio\n")
    print("| Outcome | Estimate | 95% Student interval | 95% bootstrap |")
    print("|---|---:|---:|---:|")
    for name, s in stats.items():
        print(
            f"| {name} | {s['estimate']:.5f} | [{s['t_low']:.5f}, {s['t_high']:.5f}] | [{s['boot_low']:.5f}, {s['boot_high']:.5f}] |"
        )
    print(
        "\nFour independent seed pairs on one fixed split, three degrees of freedom. Bootstrap bounds enumerate 256 paired resamples. Time ratios are geometric means on a log scale. Individual intervals do not control joint coverage. Even four signs in agreement have a two-sided sign-test p-value of 0.125. Repeated checkpoints describe the same runs.\n"
    )
    print(
        "| Seed | First depth | Blocks | First ≤ 2.00 BPB, step / fit time | Watch BPB by 120 s (step) | Through reload s | Test BPB | Accuracy |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, pair in enumerate(pairs):
        for r in pair:
            print(
                f"| {r['seed']} | {p.order(i)[0]} | {r['depth']} | {first_hit(r)} | {budget(r)} | {r['total_s']:.2f} | {r['test']['bpb']:.6f} | {r['test']['accuracy']:.3%} |"
            )
    print(
        "\nThe 120-second comparison takes the last recorded watch point inside the limit. Fitting includes model setup, compilation and evaluation every 512 steps. Reload adds checkpoint writing, weight verification and rescoring. Shared data preparation, shuffling, tuning and test scoring are outside those timers. Hardware load and power were uncontrolled.\n"
    )
    print("## Search on separate tuning files\n")
    best = select(grid)
    print(
        "| Blocks | Recipe | Peak LR | Warm-up | Residual scale | Tune BPB | Fit s | Selected |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in grid:
        i = r["recipe"]
        d = r["depth"]
        lr, warm, scale = p.GRID[i]
        print(
            f"| {d} | {i} | {lr} | {warm} | {scale} | {r['curve'][-1]['bpb']:.6f} | {r['fit_s']:.2f} | {'yes' if i == best[d] else ''} |"
        )
    costs = [sum(r["fit_s"] for r in grid if r["depth"] == d) for d in p.DEPTHS]
    print(
        f"\nFour candidates per depth, 2,048 steps each. The four-block search took {costs[0]:.2f} seconds and the eight-block search took {costs[1]:.2f} seconds. This matches the search budget in examples, with unequal compute.\n"
    )
    print("## Watch trajectory\n")
    print(
        "| Update | Four mean BPB | Eight mean BPB | Largest paired BPB change | Smallest paired accuracy change (pp) |"
    )
    print("|---|---:|---:|---:|---:|")
    for i in range(len(pairs[0][0]["curve"])):
        rows = [(a["curve"][i], b["curve"][i]) for a, b in pairs]
        print(
            f"| {rows[0][0]['step']:,} | {mean(a['bpb'] for a, b in rows):.5f} | {mean(b['bpb'] for a, b in rows):.5f} | {max(b['bpb'] - a['bpb'] for a, b in rows):+.5f} | {min(100 * (b['accuracy'] - a['accuracy']) for a, b in rows):+.3f} |"
        )
    print(
        "\n[Protocol](../../capacity_protocol.md) · [Recipes](grid.json) · [Raw confirmation runs](runs/) · [Environment](manifest.json)"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    state = load(args.root)
    if args.data:
        verify(*state, args.data, args.download)
    render(*state)
