"""Rebuild the depth comparison from logs, with no training dependencies."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

import stream_plan as p
from research import interval, params

PARTS = ("valid", "test", "transfer")
N = params(p.WIDTH, p.DEPTH)
SHORT = params(p.WIDTH, p.INITIAL)
STEP_TOKENS = p.BATCH * 128


def require(ok, why):
    if not ok:
        raise ValueError(why)


def valid_score(x, n):
    return x["tokens"] == n and 0 <= x["accuracy"] <= 1 and 0 <= x["bpb"] < math.inf


def validate(r, seed, arm):
    short = 0 if arm == "full" else p.SWITCH
    require(
        r["seed"] == int(seed)
        and r["arm"] == arm
        and r["steps"] == p.STEPS
        and r["short_steps"] == short,
        "Unexpected training schedule",
    )
    require(
        r["parameters"] == N and r["optimizer_steps"] == [p.STEPS - short, p.STEPS],
        "Wrong model or optimizer step count",
    )
    require(
        r["initial_gap"] == 0 and r["transfer_gap"] == (0 if short else None),
        "Logits differ at transfer",
    )
    require(
        r["overflows"] >= 0
        and len(r["train_nll"]) == p.STEPS
        and all(0 <= v < math.inf for v in r["train_nll"]),
        "Incomplete training",
    )
    require(
        0 < r["peak_bytes"] <= r["reserved_bytes"]
        and 0 < r["setup_s"] < r["elapsed_s"] < math.inf
        and 0 < r["validation_s"] < r["elapsed_s"],
        "Invalid resource record",
    )
    require(
        [e["step"] for e in r["curve"]] == list(range(0, p.STEPS + 1, p.EVERY)),
        "Invalid validation grid",
    )
    t = r["setup_s"]
    for e in r["curve"]:
        require(
            valid_score(e, 65536) and t < e["elapsed_s"] <= r["elapsed_s"],
            "Incomplete trajectory",
        )
        t = e["elapsed_s"]
    for key in ("test", "transfer"):
        require(valid_score(r[key], 131072), "Invalid endpoint")
    require(
        all(
            len(r[k]) == 64 and int(r[k], 16) >= 0
            for k in ("order", "initial", "final")
        ),
        "Missing fingerprints",
    )


def read(path):
    return json.loads(path.read_bytes())


def load(root):
    meta = read(root / "manifest.json")
    require(
        list(meta["orders"].items()) == list(p.ORDERS.items()), "Unexpected pair order"
    )
    expected = {f"{s}-{arm}.json" for s, arms in p.ORDERS.items() for arm in arms}
    require(
        {f.name for f in (root / "runs").glob("*.json")} == expected,
        "Incomplete experiment",
    )
    pairs = []
    for seed, arms in p.ORDERS.items():
        runs = {k: read(root / "runs" / f"{seed}-{k}.json") for k in arms}
        for k, r in runs.items():
            validate(r, seed, k)
        a, b = runs["full"], runs["grow"]
        require(
            all(a[k] == b[k] for k in ("order", "initial"))
            and all(a["curve"][0][k] == b["curve"][0][k] for k in ("accuracy", "bpb")),
            "Unmatched starts",
        )
        pairs.append((a, b))
    for key in ("order", "initial"):
        require(len({a[key] for a, b in pairs}) == len(pairs), "Duplicate seed stream")
    return meta, pairs


def first(r, goal=p.TARGET):
    return next((e for e in r["curve"] if e["bpb"] <= goal), None)


def metric(r, part):
    return r["curve"][-1] if part == "valid" else r[part]


def work(r, step=p.STEPS):
    small = min(step, r["short_steps"])
    return 6 * STEP_TOKENS * (small * SHORT + (step - small) * N) / 1e12


def effects(a, b):
    v = dict(
        speed=math.log(a["elapsed_s"] / b["elapsed_s"]),
        seconds=a["elapsed_s"] - b["elapsed_s"],
    )
    for k in PARTS:
        left, right = metric(a, k), metric(b, k)
        v[k + "_bpb"] = right["bpb"] - left["bpb"]
        v[k + "_pp"] = 100 * (right["accuracy"] - left["accuracy"])
    return v


def pass_rule(x, transfer=False):
    return (
        x["speed"] > 0
        and x["valid_bpb"] <= 0
        and x["test_bpb"] <= 0
        and x["test_pp"] >= 0
        and (not transfer or (x["transfer_bpb"] <= 0 and x["transfer_pp"] >= 0))
    )


def analyze(pairs):
    diffs = [effects(a, b) for a, b in pairs]
    stats = {
        key: interval([d[key] for d in diffs], log=key == "speed") for key in diffs[0]
    }
    bounds = {
        key: s["t_high" if key.endswith("bpb") else "t_low"] for key, s in stats.items()
    }
    bounds["speed"] = math.log(bounds["speed"])
    return diffs, stats, bounds


def ledger(pairs):
    writer = None
    for a, b in pairs:
        for i, k in enumerate(p.ORDERS[str(a["seed"])], 1):
            r = a if k == "full" else b
            best = min(r["curve"], key=lambda x: x["bpb"])
            hit = first(r)
            entry = dict(
                seed=r["seed"],
                arm=k,
                position=i,
                steps=r["steps"],
                short_steps=r["short_steps"],
                parameters=N,
                targets=p.STEPS * STEP_TOKENS,
                elapsed_s=r["elapsed_s"],
                setup_s=r["setup_s"],
                validation_s=r["validation_s"],
                overflows=r["overflows"],
                peak_bytes=r["peak_bytes"],
                training_tflop_proxy=work(r),
                initial_bpb=r["curve"][0]["bpb"],
                best_step=best["step"],
                best_valid_bpb=best["bpb"],
                target=p.TARGET,
                first_step=hit["step"] if hit else None,
                first_seconds=hit["elapsed_s"] if hit else None,
            )
            for part in PARTS:
                for key in ("bpb", "accuracy"):
                    entry[part + "_" + key] = metric(r, part)[key]
            for key in ("order", "initial", "final"):
                entry[key + "_sha256"] = r[key]
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(entry), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(entry)


def describe(stats):
    print(
        "| Paired measure | Estimate | 95% Student interval | 95% bootstrap | Sample SD |"
    )
    print("|---|---:|---:|---:|---:|")
    for k, v in stats.items():
        name = {"speed": "Speed (×)", "seconds": "Seconds saved"}.get(
            k,
            k.replace("valid_", "Validation ")
            .replace("test_", "Test ")
            .replace("transfer_", "Transfer ")
            .replace("bpb", "BPB")
            .replace("pp", "accuracy (pp)"),
        )
        print(
            f"| {name} | {v['estimate']:.5f} | [{v['t_low']:.5f}, {v['t_high']:.5f}] | [{v['boot_low']:.5f}, {v['boot_high']:.5f}] | {v['sd']:.5f} |"
        )


def render(root, meta, pairs):
    diffs, stats, bounds = analyze(pairs)

    def verdict(extra):
        n = sum(pass_rule(x, extra) for x in diffs)
        return (
            "passed" if pass_rule(bounds, extra) else "failed"
        ) + f" ({n}/4 strict wins)"

    print("# A matched 2,048-step depth experiment on a Tesla T4\n")
    print(
        f"**The primary interval rule {verdict(False)}.** The additional cross-project rule {verdict(True)}. The speed ratio over all updates was {stats['speed']['estimate']:.3f}×. The same-project test changed by {stats['test_bpb']['estimate']:+.5f} bits per byte (BPB) and {stats['test_pp']['estimate']:+.3f} accuracy percentage points.\n"
    )
    print("![Validation BPB by wall time and updates](comparison.svg)\n")
    print(
        "Both arms start with the **same 113,849,856 weights** within a pair. The first four blocks have ordinary random residual projections. The final twelve blocks start as identities in both arms. Full updates every block from the start. Grow trains four blocks for 1,536 steps and all sixteen for the last 512. The learning rate, optimizer settings, batches and evaluation grid match. This compares the two schedules under a shared identity initialization. Conventional random initialization in all sixteen blocks remains a separate baseline.\n"
    )
    print("## Endpoint means\n")
    print(
        "| Schedule | Seconds | Validation BPB | Validation acc. | Test BPB | Test acc. | Transfer BPB | Transfer acc. |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    groups = list(zip(*pairs, strict=True))
    for group in groups:
        cells = []
        for k in PARTS:
            cells.extend(
                [
                    f"{mean(metric(r, k)['bpb'] for r in group):.5f}",
                    f"{mean(metric(r, k)['accuracy'] for r in group):.3%}",
                ]
            )
        print(
            f"| {group[0]['arm']} | {mean(r['elapsed_s'] for r in group):.2f} | "
            + " | ".join(cells)
            + " |"
        )
    if (root / "reference.json").exists():
        ref = read(root / "reference.json")
        require(ref["data"] == meta["data"], "Different reference split")
        cells = []
        for k in PARTS:
            cells.extend(
                [
                    f"{ref['scores'][k]['bpb']:.5f}",
                    f"{ref['scores'][k]['accuracy']:.3%}",
                ]
            )
        print("| Eight-byte table | — | " + " | ".join(cells) + " |")
        print(
            "\nThe table is a descriptive reference fitted separately with [the earlier estimator](../../stream_reference.py) and a fixed 0.80 logit multiplier. This CPU reference has no paired time or seed interval. Neither neural model uses it. Its scores are never used for selection."
        )
    print("\n## Paired effects at step 2,048\n")
    print(
        "Speed divides full time by growth time. Time saved subtracts growth time from full time. BPB and accuracy differences subtract full from growth. Negative BPB and positive accuracy changes favor growth. Accuracy is in percentage points.\n"
    )
    describe(stats)
    print(
        "\n| Seed | First run | Full s | Grow s | Speed | Δ valid BPB | Δ test BPB | Δ test pp | Δ transfer BPB | Δ transfer pp | Strict win |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for (a, b), d in zip(pairs, diffs, strict=True):
        print(
            f"| {a['seed']} | {p.ORDERS[str(a['seed'])][0]} | {a['elapsed_s']:.2f} | {b['elapsed_s']:.2f} | {math.exp(d['speed']):.3f}× | {d['valid_bpb']:+.5f} | {d['test_bpb']:+.5f} | {d['test_pp']:+.3f} | {d['transfer_bpb']:+.5f} | {d['transfer_pp']:+.3f} | {'yes' if pass_rule(d) else 'no'} |"
        )
    print(
        "\nThe primary rule needs a lower speed bound above one, upper validation and test BPB bounds at or below zero and a lower test accuracy bound of zero or better. The cross-project rule additionally requires the same BPB and accuracy bounds on transfer. These are individual 95% Student intervals over four paired runs with three degrees of freedom. Bootstrap limits enumerate all 256 ordered resamples of four pairs. Speed uses log ratios, including for its SD. Even four signs in agreement have a two-sided sign-test p-value of 0.125. Seed variation on a single corpus and GPU cannot capture variability across corpora and sessions.\n"
    )
    for arm in ("full", "grow"):
        subset = [
            d
            for (a, _), d in zip(pairs, diffs, strict=True)
            if p.ORDERS[str(a["seed"])][0] == arm
        ]
        print(
            f"- {arm.capitalize()} first, two pairs. Geometric speed {math.exp(mean(x['speed'] for x in subset)):.3f}×, mean test BPB change {mean(x['test_bpb'] for x in subset):+.5f}."
        )
    print(f"\n## Time to {p.TARGET:.2f} validation BPB\n")
    print(
        "Every validation forward executes all 16 blocks. Dormant blocks remain exact identities until the switch. The target can therefore be reached before those blocks receive any gradient. The first observed hit has a 128-update resolution. An unobserved crossing is a miss. Test accuracy is measured only at the end.\n"
    )
    print(
        "| Seed | Full step / seconds | Grow step / seconds | Best full BPB (step) | Best grow BPB (step) |"
    )
    print("|---|---:|---:|---:|---:|")

    def best(r):
        e = min(r["curve"], key=lambda v: v["bpb"])
        return f"{e['bpb']:.5f} ({e['step']})"

    def hit(e):
        return "miss" if e is None else f"{e['step']} / {e['elapsed_s']:.2f}"

    logs = []
    for a, b in pairs:
        i, j = first(a), first(b)
        print(f"| {a['seed']} | {hit(i)} | {hit(j)} | {best(a)} | {best(b)} |")
        if i and j:
            logs.append(math.log(i["elapsed_s"] / j["elapsed_s"]))
    if len(logs) == len(pairs):
        q = interval(logs, log=True)
        print(
            f"\nGeometric speed to the validation target was {q['estimate']:.3f}× (95% t interval {q['t_low']:.3f}–{q['t_high']:.3f}×)."
        )
    else:
        print(
            f"\nBoth schedules reached the target in {len(logs)} of four pairs. No overall ratio is estimated from incomplete pairs."
        )
    print("\n### How long to match the reference endpoint?\n")
    print(
        "This retrospective check takes each full run's final validation loss as a threshold. The two schedules are compared at their first recorded hits. A lower time to an easy target can coexist with a miss at a more demanding threshold.\n"
    )
    print("| Seed | Reference BPB | Full step / seconds | Grow step / seconds |")
    print("|---|---:|---:|---:|")
    for a, b in pairs:
        target = a["curve"][-1]["bpb"]
        print(
            f"| {a['seed']} | {target:.5f} | {hit(first(a, target))} | {hit(first(b, target))} |"
        )
    ratios = []
    for a, b in pairs:
        target = a["curve"][-1]["bpb"]
        i, j = first(a, target), first(b, target)
        if i and j:
            ratios.append(math.log(i["elapsed_s"] / j["elapsed_s"]))
    if len(ratios) == len(pairs):
        q = interval(ratios, log=True)
        print(
            f"\nThe geometric ratio for matching each reference endpoint was {q['estimate']:.3f}× (95% paired t interval {q['t_low']:.3f}–{q['t_high']:.3f}×). This comparison uses development scores selected after the runs. It cannot provide a test-set time to quality."
        )
    print("\n## Resource accounting\n")
    print(
        "| Mean per run | Setup s | Validation s | Other timed work s | Targets/s | Peak allocated GiB | Peak reserved GiB | Approx. TFLOP | Retries (total) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group in groups:
        t, setup, validation, mem, reserved = [
            mean(r[k] for r in group)
            for k in (
                "elapsed_s",
                "setup_s",
                "validation_s",
                "peak_bytes",
                "reserved_bytes",
            )
        ]
        print(
            f"| {group[0]['arm']} | {setup:.2f} | {validation:.2f} | {t - setup - validation:.2f} | {p.STEPS * STEP_TOKENS / t:,.0f} | {mem / 2**30:.2f} | {reserved / 2**30:.2f} | {work(group[0]):,.1f} | {sum(r['overflows'] for r in group)} |"
        )
    sa, sb = [mean(r["elapsed_s"] for r in group) for group in groups]
    print(
        f"\n- One training pass uses {p.STEPS:,} × {p.BATCH} × 128 = {p.STEPS * STEP_TOKENS:,} targets. A four-block forward uses {SHORT:,} parameters, including embeddings and the head. All weights are resident from the start. The 6ND training estimate uses 6 × {STEP_TOKENS:,} × (short updates × {SHORT:,} + full updates × {N:,}). Estimated work fell by {1 - work(pairs[0][1]) / work(pairs[0][0]):.1%}. This proxy omits attention score products, retries, validation and optimizer work."
    )
    print(
        f"- The full-schedule time reduction was {(sa - sb) / sa:.1%}, or {(sa - sb) / 3600:.5f} GPU-hours per run. Multiply by an hourly rate for a conditional cost estimate. This measures a fixed update budget. There was no metered financial saving."
    )
    print(
        "- Timers include construction, initial fingerprints, transferring train and validation rows to the device, optimizer setup, switch checks, updates, overflow retries and 17 full-depth validation passes. Warm-up, common data downloads and sampling, final weight hashing, test scoring and disk writes are excluded. Peak bytes use the PyTorch CUDA allocator."
    )
    print(
        f"- {meta['hardware']} in Google Colab, PyTorch {meta['torch']}, CUDA {meta['cuda']}, Python {meta['python']} and NumPy {meta['numpy']}. FP16 autocast with FP32 optimizer state. Power limits and external GPU load were unobserved."
    )
    print(
        "- The 16,384 training windows came from 322 files in SQLite and Protocol Buffers. Validation has 65,536 positions in 44 other files. The same-project test has 131,072 positions in 48 more files. Transfer uses 131,072 positions from Zstandard and Dear ImGui. Deduplication excludes exact 129-byte matches. Similar code can remain. These metrics measure next-byte prediction. They cannot establish program correctness."
    )
    print(
        "\n[Fixed design](../../stream_protocol.md) · [Run ledger](runs.csv) · [Raw JSON](runs/) · [Environment and hashes](manifest.json) · [Reproduction](../../BENCHMARKS.md)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--csv", action="store_true")
    formats.add_argument("--svg", action="store_true")
    args = parser.parse_args()
    meta, pairs = load(args.root)
    if args.csv:
        ledger(pairs)
    elif args.svg:
        from stream_chart import chart

        chart(pairs)
    else:
        render(args.root, meta, pairs)
