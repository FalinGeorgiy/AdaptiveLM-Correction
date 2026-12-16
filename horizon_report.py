"""Audit matched runs and regenerate the three-epoch reports without MLX."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import extended_design as ext
from horizon_design import EVERY, SCREEN, STEPS, SWITCH, TARGET, choose, orders
from research import interval, params

WIDE = params(768, 16)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def first_hit(r, target):
    return next((e for e in r["curve"] if e["wide"] and e["bpb"] <= target), None)


def valid_score(e, tokens):
    return (
        e["tokens"] == tokens
        and 0 <= e["accuracy"] <= 1
        and math.isfinite(e["bpb"])
        and e["bpb"] >= 0
    )


def check_run(r, seed, mode, phase):
    extended = phase in ("extended", "recipes", "checkpoint")
    n = SWITCH[mode]
    require(
        (r["method"], r["seed"], r["compact_steps"], r["steps"])
        == (mode, int(seed), n, STEPS),
        "Wrong method, seed or schedule",
    )
    require(
        r["parameters"]
        == (params(256, 15 if extended else 6) if mode == "compact" else WIDE),
        "Wrong architecture",
    )
    require(
        len(r["train_nll"]) == STEPS and math.isfinite(sum(r["train_nll"])),
        "Missing or invalid losses",
    )
    require(
        ("test" in r) == (phase not in ("screen", "checkpoint")),
        "Test isolation failure",
    )
    if phase not in ("screen", "checkpoint"):
        require(
            valid_score(r["test"], 32768 if extended else 16384), "Invalid test score"
        )
    if phase == "recipes" and mode == "wide":
        require(
            r["readout_scale"] == ext.SCALE and "compact_peak" not in r,
            "Different wide correction",
        )
    elif extended:
        require(
            (r["readout_scale"], r["compact_peak"]) == (ext.SCALE, ext.COMPACT_PEAK),
            "Different correction",
        )
    require(
        [e["step"] for e in r["curve"]] == list(range(0, STEPS + 1, EVERY)),
        "Incomplete trajectory",
    )
    last = 0
    for e in r["curve"]:
        require(
            last < e["elapsed_s"] <= r["elapsed_s"] and valid_score(e, 12288),
            "Invalid timer or score",
        )
        require(e["wide"] == (n == 0 or e["step"] > n), "Wrong width on trajectory")
        last = e["elapsed_s"]
    require(
        0 < r["build_s"] <= r["elapsed_s"] < math.inf and r["peak_mlx_bytes"] > 0,
        "Invalid cost",
    )
    if mode not in ("previous", "compact"):
        require(0 <= r["max_logit_gap"] <= 0.005, "Changed logits at transfer")
    probes = ([1] if not extended and n else []) + ([n + 1] if n < STEPS else [])
    require([t["step"] for t in r["calibration"]] == probes, "Wrong rate probes")


def load_phase(root, phase, schedule):
    folder = root / phase
    meta = json.loads((folder / "manifest.json").read_bytes())
    require(
        meta["phase"] == phase
        and list(meta["orders"].items()) == list(schedule.items()),
        "Different order",
    )
    extended = phase in ("extended", "recipes")
    require(
        (meta["steps"], meta["epochs"], meta["every"], meta["target"])
        == (
            STEPS,
            3,
            EVERY,
            ext.RECIPE_TARGET
            if phase == "recipes"
            else ext.TARGET
            if extended
            else TARGET,
        ),
        "Different budget",
    )
    require(
        (
            meta["wide"]["width"],
            meta["wide"]["layers"],
            meta["wide"]["batch"],
            meta["wide"]["context"],
        )
        == (768, 16, 32, 128),
        "Wrong full config",
    )
    require(
        (meta["mid"]["width"], meta["mid"]["layers"]) == (256, 15 if extended else 6),
        "Wrong compact config",
    )
    files = {f"{s}-{k}.json" for s, arms in schedule.items() for k in arms}
    require(
        files == {p.name for p in (folder / "runs").glob("*.json")},
        "Unexpected or missing trials",
    )
    blocks = []
    for seed, arms in schedule.items():
        by_mode = {}
        for k in arms:
            r = json.loads((folder / "runs" / f"{seed}-{k}.json").read_bytes())
            check_run(r, seed, k, phase)
            by_mode[k] = r
        require(
            len({r["order"] for r in by_mode.values()}) == 1, "Unpaired training stream"
        )
        for key, skip in (
            ("wide_hash", {"compact"}),
            ("prior_hash", {"compact", "previous"}),
        ):
            hashes = {r[key] for k, r in by_mode.items() if k not in skip}
            count = 2 if phase == "recipes" and key == "prior_hash" else 1
            require(
                len(hashes) == count and None not in hashes,
                "Unexpected initialization hashes",
            )
        blocks.append(by_mode)
    return meta, blocks


def load(root, extended, recipes=False):
    if recipes:
        meta, blocks = load_phase(root, "recipes", ext.RECIPE_ORDERS)
        return meta, blocks, "late", None
    if extended:
        meta, blocks = load_phase(root, "extended", ext.ORDERS)
        return meta, blocks, "late", None
    dev, screen = load_phase(root, "screen", {"185701": list(SCREEN)})
    choice = choose(screen[0])
    meta, blocks = load_phase(root, "confirm", orders(choice))
    for k in ("datasets", "sources", "mlx", "hardware", "numpy", "device", "python"):
        require(dev[k] == meta[k], "Different " + k)
    require(
        meta["screen"]
        == {
            k: hashlib.sha256(
                (root / "screen/runs" / f"185701-{k}.json").read_bytes()
            ).hexdigest()
            for k in SCREEN
        },
        "Changed validation screen",
    )
    return meta, blocks, choice, screen[0]


def changes(a, b):
    v, w = a["curve"][-1], b["curve"][-1]
    return [
        math.log(a["elapsed_s"] / b["elapsed_s"]),
        a["elapsed_s"] - b["elapsed_s"],
        w["bpb"] - v["bpb"],
        b["test"]["bpb"] - a["test"]["bpb"],
        100 * (w["accuracy"] - v["accuracy"]),
        100 * (b["test"]["accuracy"] - a["test"]["accuracy"]),
        100 * (b["test"]["accuracy"] / a["test"]["accuracy"] - 1),
    ]


def passed(speed, valid, test, accuracy):
    return speed > 1 and valid <= 0 and test <= 0 and accuracy >= 0


def paired(blocks, choice):
    rows = [changes(b["wide"], b[choice]) for b in blocks]
    ci = [
        interval(list(x), log=(i == 0)) for i, x in enumerate(zip(*rows, strict=True))
    ]
    wins = sum(passed(math.exp(x[0]), x[2], x[3], x[5]) for x in rows)
    gate = passed(ci[0]["t_low"], ci[2]["t_high"], ci[3]["t_high"], ci[5]["t_low"])
    return rows, ci, wins, gate


def flops(r, small):
    n = r["compact_steps"]
    return 6 * 32 * 128 * (n * small + (STEPS - n) * WIDE) / 1e12


def costs(r):
    return (
        r["elapsed_s"],
        r["curve"][-1]["bpb"],
        r["test"]["bpb"],
        -r["test"]["accuracy"],
    )


def dominated(points, k):
    return any(
        all(a <= b for a, b in zip(p, points[k], strict=True)) and p != points[k]
        for p in points.values()
    )


def report(meta, blocks, choice, screen):
    recipes = meta["phase"] == "recipes"
    extended = meta["phase"] == "extended"
    target = meta["target"]
    short = "F" if recipes else "E" if extended else "D"
    small = params(256, meta["mid"]["layers"])
    modes = ["wide", choice] + (["compact"] if extended else [])
    title = (
        "Eight-byte initialization with a scaled readout"
        if extended
        else "Four-byte initialization and delayed expansion"
    )
    if recipes:
        title = "Four-byte full width vs eight-byte growth"
    rows, ci, wins, gate = paired(blocks, choice)
    print(f"# {title} on {short}\n")
    print(
        f"**Joint interval criterion {'passed' if gate else 'failed'}.** {wins} of {len(blocks)} seed pairs finished faster with no worse validation BPB, test BPB or test accuracy. The reference trains at 113,849,856 parameters throughout. The challenger takes {SWITCH[choice]} compact updates at {small:,} parameters, then {STEPS - SWITCH[choice]} at full size.\n"
    )
    print(
        f"![Mean validation loss against time and updates]({'recipes' if recipes else 'extended' if extended else 'comparison'}.svg)\n"
    )
    if recipes:
        print(
            "F compares the entire recipe on four more test files. Both arms use a 0.80 readout multiplier. The four-byte wide and eight-byte late models start from different predictors. This contrast mixes initialization, compact learning rate, optimizer restart and expansion. See [the matched study](extended.md) to isolate the training schedule.\n"
        )
    elif extended:
        print(
            "E uses D training and validation windows with a **new test** on four other files. Both wide and late have eight-byte initialization and the same output scale of 0.80. Compact runs last in every block. Use within-study comparisons only.\n"
        )
    else:
        print("## Validation screen\n")
        print(
            "Seed 185701. Early losses can be better than the final checkpoint. The prespecified choice considers only middle and late.\n"
        )
        print(
            "| Arm | Start BPB | Minimum BPB (step) | Last three mean | Final BPB | Accuracy | Seconds |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|")
        for arm, r in screen.items():
            c = r["curve"]
            best = min(c, key=lambda e: e["bpb"])
            print(
                f"| {arm} | {c[0]['bpb']:.5f} | {best['bpb']:.5f} ({best['step']}) | {mean(e['bpb'] for e in c[-3:]):.5f} | {c[-1]['bpb']:.5f} | {c[-1]['accuracy']:.2%} | {r['elapsed_s']:.2f} |"
            )
        print(
            f"\nThe screen selected **{choice}**. Previous uses the earlier three-byte full-width recipe. Compact stays at {small:,} parameters. Neither control received a test score here.\n"
        )
    print("## Complete schedules\n")
    print(
        "Arithmetic means over four seeds. Lower bits per byte (BPB) is better. The Pareto comparison uses seconds, validation BPB, test BPB and test accuracy on these means. It ignores model size and statistical uncertainty.\n"
    )
    print(
        "| Arm | Seconds | Valid BPB | Valid acc. | Test BPB | Test acc. | Peak GiB | Approx. TFLOP | Pareto |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    points = {
        k: tuple(map(mean, zip(*(costs(b[k]) for b in blocks), strict=True)))
        for k in modes
    }
    for k in modes:
        t, v, y, negative = points[k]
        acc = mean(b[k]["curve"][-1]["accuracy"] for b in blocks)
        mem = mean(b[k]["peak_mlx_bytes"] for b in blocks) / 2**30
        print(
            f"| {k} | {t:.2f} | {v:.5f} | {acc:.3%} | {y:.5f} | {-negative:.3%} | {mem:.2f} | {flops(blocks[0][k], small):.2f} | {'no' if dominated(points, k) else 'yes'} |"
        )
    print("\n### Did training itself improve validation loss?\n")
    print(
        "Means across seeds at each step. The best common step minimizes mean validation BPB, including step zero. Changes are final minus initial. A positive change means training increased loss. Compact checkpoints are eligible in this diagnostic.\n"
    )
    print(
        "| Arm | Start BPB | Best step | Best mean BPB | Final BPB | Change | Final below start |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for k in modes:
        curves = [b[k]["curve"] for b in blocks]
        avgs = [mean(e["bpb"] for e in events) for events in zip(*curves, strict=True)]
        best_step = avgs.index(min(avgs)) * EVERY
        improved = sum(c[-1]["bpb"] < c[0]["bpb"] for c in curves)
        print(
            f"| {k} | {avgs[0]:.5f} | {best_step} | {min(avgs):.5f} | {avgs[-1]:.5f} | {avgs[-1] - avgs[0]:+.5f} | {improved}/{len(blocks)} |"
        )
    if recipes:
        print("\n### Where does the final gap come from?\n")
        print(
            "Pair seeds before averaging. For each metric the final gap equals the starting gap plus the difference between training changes. Gaps are late minus wide. The BPB and accuracy signs have opposite meanings.\n"
        )
        print(
            "| Validation metric | Gap at step 0 | Gap from subsequent changes (95% t) | Gap at step 96 |"
        )
        print("|---|---:|---:|---:|")
        for field, mult, label in (
            ("bpb", 1, "BPB"),
            ("accuracy", 100, "Accuracy (pp)"),
        ):

            def gaps(i):
                return [
                    mult * (b[choice]["curve"][i][field] - b["wide"]["curve"][i][field])
                    for b in blocks
                ]

            before, after = gaps(0), gaps(-1)
            q = interval([y - x for x, y in zip(before, after, strict=True)])
            print(
                f"| {label} | {mean(before):+.5f} | {q['estimate']:+.5f} [{q['t_low']:+.5f}, {q['t_high']:+.5f}] | {mean(after):+.5f} |"
            )
        print(
            "\nStep zero compares different initialized functions. Changes include both training and transfer. This is an accounting identity. It cannot identify the separate causal effects of the history length, the number of selected contexts or the optimizer. Test scores are available only at step 96."
        )
    print("\n## Paired effects\n")
    print(
        f"Speed is wide seconds divided by {choice} seconds. Time saved is wide minus {choice}. Quality differences are {choice} minus wide. Accuracy changes are percentage points (pp) or relative percent. Confidence limits use four paired differences, Student t with three degrees of freedom and all 256 ordered paired bootstrap resamples. Speed uses the log scale.\n"
    )
    print("| Measure | Estimate | Paired 95% t interval | Bootstrap 95% | Sample SD |")
    print("|---|---:|---:|---:|---:|")
    labels = [
        "Speed (×, SD on log scale)",
        "Seconds saved",
        "Validation BPB",
        "Test BPB",
        "Validation accuracy (pp)",
        "Test accuracy (pp)",
        "Test accuracy (relative %)",
    ]
    for label, q in zip(labels, ci, strict=True):
        print(
            f"| {label} | {q['estimate']:.5f} | [{q['t_low']:.5f}, {q['t_high']:.5f}] | [{q['boot_low']:.5f}, {q['boot_high']:.5f}] | {q['sd']:.5f} |"
        )
    print(
        "\nThe joint rule requires the speed interval above one, both BPB intervals at or below zero and the test accuracy interval at or above zero. Validation accuracy is descriptive. These are individual intervals. With four independent signs even a unanimous change has two-sided sign-test p = 0.125. The intervals describe variation between seeds under a single training and test draw.\n"
    )
    print(
        "| Seed | First | Speed | Δ valid BPB | Δ test BPB | Δ test pp | Strict win |"
    )
    print("|---|---|---:|---:|---:|---:|---|")
    for b, x in zip(blocks, rows, strict=True):
        win = passed(math.exp(x[0]), x[2], x[3], x[5])
        print(
            f"| {b['wide']['seed']} | {next(iter(b))} | {math.exp(x[0]):.3f}× | {x[2]:+.5f} | {x[3]:+.5f} | {x[5]:+.3f} | {'yes' if win else 'no'} |"
        )
    print("\nOrder sensitivity is descriptive with two pairs per order.\n")
    for arm in ("wide", choice):
        xs = [x for b, x in zip(blocks, rows, strict=True) if next(iter(b)) == arm]
        print(
            f"- {arm.capitalize()} first gave {math.exp(mean(x[0] for x in xs)):.3f}× geometric speed and {mean(x[3] for x in xs):+.5f} mean test BPB change."
        )
    print(f"\n## Time to {target:.3f} validation BPB\n")
    print(
        "Only full-size checkpoints qualify. Cells report the first qualifying step and cumulative seconds. A miss is right-censored at the end of the schedule. The score immediately before expansion still belongs to the compact model. No interpolation between eight-step checkpoints.\n"
    )
    print(
        f"| Seed | Wide | {choice.capitalize()} | Best wide BPB | Best {choice} BPB after growth |"
    )
    print("|---|---:|---:|---:|---:|")

    def hit(e):
        return "miss" if e is None else f"{e['step']} / {e['elapsed_s']:.2f} s"

    def best(r):
        return min(e["bpb"] for e in r["curve"] if e["wide"])

    both = []
    for b in blocks:
        a, c = b["wide"], b[choice]
        i, j = first_hit(a, target), first_hit(c, target)
        print(f"| {a['seed']} | {hit(i)} | {hit(j)} | {best(a):.5f} | {best(c):.5f} |")
        if i and j:
            both.append(math.log(i["elapsed_s"] / j["elapsed_s"]))
    print()
    if len(both) == len(blocks):
        v = interval(both, log=True)
        print(
            f"Time-to-target ratio {v['estimate']:.3f}× with paired t interval [{v['t_low']:.3f}, {v['t_high']:.3f}]."
        )
    else:
        print(
            f"Both arms crossed in {len(both)} of {len(blocks)} pairs. A complete paired time-to-target ratio is unavailable."
        )
    print("\n### Time to the best observed wide validation score\n")
    print(
        "This retrospective comparison includes step zero. It gives the first measured full-size hit for each arm. The best observed reference checkpoint is selected after training.\n"
    )
    print("| Seed | Best wide BPB | Wide step / time | Growth step / time |")
    print("|---|---:|---:|---:|")
    for b in blocks:
        a, c = b["wide"], b[choice]
        goal = best(a)
        print(
            f"| {a['seed']} | {goal:.5f} | {hit(first_hit(a, goal))} | {hit(first_hit(c, goal))} |"
        )
    f, g = [flops(blocks[0][arm], small) for arm in ("wide", choice)]
    priors = "different" if recipes else "matched"
    gap = max(b[k]["max_logit_gap"] for b in blocks for k in ("wide", choice))
    print("\n## Interpretation and accounting\n")
    for k in modes:
        n = points[k][0]
        build = mean(b[k]["build_s"] for b in blocks)
        switch = mean(b[k]["switch_s"] for b in blocks)
        print(
            f"- {k.capitalize()} averaged {build:.2f} s for setup, {switch:.2f} s for transfer checks and {n - build - switch:.2f} s for remaining training and evaluation. Effective throughput was {393216 / n:,.0f} training targets/s including overhead."
        )
    print(
        f"- Estimated training matrix work uses 6 × 4,096 × (compact steps × {small:,} + wide steps × {WIDE:,}). It falls from {f:.2f} to {g:.2f} trillion FLOPs ({1 - g / f:.1%}). This proxy omits attention score products, AdamW, probes, initialization, growth and validation. It is not a hardware counter."
    )
    print(
        f"- The mean difference of {ci[1]['estimate']:.2f} s equals {ci[1]['estimate'] / 3600:.5f} T4 hours per schedule. Multiply by a local hourly rate for a conditional cost difference. This calculation assumes a fully occupied GPU and identical billing. There is no measured end-to-end monetary saving at convergence."
    )
    print(
        f"- All fits used {meta['hardware']}, MLX {meta['mlx']}, NumPy {meta['numpy']} and Python {meta['python']}. Peak memory is the per-fit MLX allocation peak, averaged across seeds. Other CUDA allocations and reserved memory are outside that metric."
    )
    print(
        f"- The largest measured transfer discrepancy was {gap:.6g} logits on two training rows. Both full-size schedules have matched random initialization hashes and training order, with {priors} prior hashes within each pair. The rate probe and optimizer restart differ between stages."
    )
    print(
        "- Each timer includes construction, initial fingerprints, training, rate probes, expansion checks and 13 validation passes. Exclusions include common data preparation, warm-up, test evaluation, final hashing and checkpoint I/O. Top-level epochs and logged rates govern the runs. Per-size config defaults are templates."
    )
    print(
        "- Three passes over 1,024 windows process 393,216 targets, including repeats. Validation covers 12,288 positions. The evaluation is byte prediction on code. Repeating seeds cannot establish performance on independent projects, convergence or the cost of large-corpus pretraining."
    )
    protocol = "recipes" if recipes else "extended" if extended else "horizon"
    raw = "recipes" if recipes else "extended" if extended else "confirm"
    print(
        f"\n[Protocol](../../{protocol}_protocol.md) · [Raw runs]({raw}/runs/) · [Environment and hashes]({raw}/manifest.json) · [Reproduction](../../BENCHMARKS.md)"
    )


def draw(meta, blocks, choice, screen):
    target = meta["target"]
    series = [
        ("wide", "#194D93", "Full width"),
        (choice, "#AF4318", f"Expand after {SWITCH[choice]}"),
    ]
    if meta["phase"] == "extended":
        series.append(("compact", "#00705D", "Compact only"))

    def average(k, key):
        return [
            mean(e[key] for e in events)
            for events in zip(*(b[k]["curve"] for b in blocks), strict=True)
        ]

    points = {
        k: (average(k, "elapsed_s"), average(k, "step"), average(k, "bpb"))
        for k, _, _ in series
    }
    values = [y for _, _, ys in points.values() for y in ys] + [target]
    bottom = math.floor(min(values) * 1000 - 1) / 1000
    inc = math.ceil((max(values) + 0.001 - bottom) * 200) / 1000
    top = bottom + 5 * inc
    xmax = math.ceil(max(v[0][-1] for v in points.values()) / 10) * 10

    def y(v):
        return 143 + 235 * (top - v) / (top - bottom)

    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="486" viewBox="0 0 1060 486" role="img" aria-labelledby="heading">'
    )
    name = (
        "Four-byte initialization"
        if screen
        else "Eight-byte initialization with output scaling"
    )
    if meta["phase"] == "recipes":
        name = "Four-byte full width vs eight-byte growth"
    print(
        f'<title id="heading">{name}. Mean validation BPB in four paired trials.</title>'
    )
    print(
        '<rect width="1060" height="486" fill="#FAFBFD" rx="14"/><g fill="#172A40" font-family="Arial, Helvetica, sans-serif">'
    )

    def label(x, y, s, size=14, anchor="start", bold=False, color="#233D58"):
        print(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{s}</text>'
        )

    def line(x1, y1, x2, y2, c, d=False, w=1):
        dashed = ' stroke-dasharray="5 5"' if d else ""
        print(
            f'<path d="M{x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}" fill="none" stroke="{c}" stroke-width="{w}"{dashed}/>'
        )

    label(34, 39, name, 24, bold=True)
    label(34, 66, "Validation bits per byte  /  lower is better", 15)
    for i, (_, color, title) in enumerate(
        series + [("goal", "#68778C", f"Goal {target:.3f}")]
    ):
        a = 35 + i * 202
        line(a, 97, a + 32, 97, color, title.startswith("Goal"), 3)
        label(a + 42, 102, title, 15, bold=True, color=color)
    for panel, left in enumerate([86, 603]):
        max_x = (xmax, 96)[panel]

        def x(a):
            return left + 414 * a / max_x

        for j in range(6):
            value = bottom + j * inc
            line(left, y(value), left + 414, y(value), "#D5DEE8")
            label(left - 12, y(value) + 4, f"{value:.3f}", 13, "end")
        for j in range(7):
            tick = max_x * j / 6
            label(x(tick), 401, f"{tick:.0f}", 13, "middle")
        line(left, y(target), left + 414, y(target), "#68778C", True, 1.5)
        for k, color, title in reversed(series):
            xx, ys = points[k][panel], points[k][2]
            coords = [(x(t), y(v)) for t, v in zip(xx, ys, strict=True)]
            path = " ".join(f"{h:.2f},{v:.2f}" for h, v in coords)
            print(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round"/>'
            )
            for j, (h, v) in enumerate(coords):
                filled = k == "wide" or j * EVERY > SWITCH[k]
                print(
                    f'<circle cx="{h:.2f}" cy="{v:.2f}" r="3.3" stroke="{color}" fill="{color if filled else "#FAFBFD"}" stroke-width="1.7"/>'
                )
        label(
            left + 207,
            428,
            ("Elapsed seconds", "Optimizer updates")[panel],
            15,
            "middle",
            True,
        )
    label(
        34,
        465,
        "Mean across four seeds at each checkpoint. Open markers indicate compact size. Filled markers indicate 113.85M parameters.",
        14,
    )
    print("</g></svg>")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--extended", action="store_true")
    group.add_argument("--recipes", action="store_true")
    p.add_argument("--svg", action="store_true")
    args = p.parse_args()
    (draw if args.svg else report)(*load(args.root, args.extended, args.recipes))
