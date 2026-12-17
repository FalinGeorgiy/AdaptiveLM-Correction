"""Post hoc comparison across tested token budgets, with no new training."""

import json
import sys
from pathlib import Path
from statistics import median

import gradient_report as early
from tall_report import read_all


def compare(r, arm, allowance):
    controls = early.controls(r)
    full = r[max(controls, key=int)]
    fast = min(
        (k for k in controls if early.drop(r, k) <= allowance + 1e-12),
        key=lambda k: r[k]["total"],
    )
    candidate = r[arm]
    ratio = full["total"] / candidate["total"]
    loss = full["accuracy"] - candidate["accuracy"]
    gap = early.drop(r, arm)
    speed = r[fast]["total"] / candidate["total"]
    return dict(
        ratio=ratio,
        loss=loss,
        gap=gap,
        speed=speed,
        fast=fast,
        eligible=gap <= allowance + 1e-12,
        three=ratio >= 3 and loss <= allowance + 1e-12,
        strict=speed > 1 and gap <= allowance + 1e-12,
    )


def render(root):
    datasets = [
        ("32M", read_all(root)),
        ("297M", early.read_all(root.parent / "gradient", "code")),
        ("1.024B", early.read_all(root.parent / "gradient", "billion")),
    ]
    out = [
        "# What if the loss allowance is six points?",
        "",
        "**Exploratory analysis.** The six-point allowance was proposed after observing the first long pair. The [registered two-point decision](README.md) is unchanged. The two early studies originally specified the two-point fixed control comparison. Applying a 3× test to them here is retrospective.",
        "",
        "Loss is the reference accuracy minus candidate accuracy, in absolute percentage points. Negative means the candidate was more accurate. Each row gives the worst loss across paired seeds and the median of within-seed time ratios. The 3× count requires a threefold reduction in pass time relative to full depth and a loss within the allowance relative to full depth on the same seed. Eligibility uses the most accurate fixed endpoint. A strict win requires eligibility and a shorter pass than the fastest eligible fixed model on that seed. Each study has three seeds.",
        "",
        "| Model | Arm | Allowance (pp) | Full / arm | Worst loss vs full | 3× count | Worst loss vs best | Eligible | Fastest depths in seed order | Fixed / arm | Strict wins |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for name, data in datasets:
        for arm in ("grad", "prefix"):
            for tol in (0.02, 0.06):
                rows = [compare(x["runs"], arm, tol) for x in data.values()]
                full = median(a["ratio"] for a in rows)
                loss = 100 * max(a["loss"] for a in rows)
                three = sum(a["three"] for a in rows)
                gap = 100 * max(a["gap"] for a in rows)
                ok = sum(a["eligible"] for a in rows)
                fastest = ", ".join(a["fast"] for a in rows)
                ratio = median(a["speed"] for a in rows)
                strict = sum(a["strict"] for a in rows)
                out.append(
                    f"| {name} | {arm} | {tol * 100:g} | {full:.3f}× | {loss:+.3f} | {three}/3 | {gap:+.3f} | {ok}/3 | {fastest} | {ratio:.3f}× | {strict}/3 |"
                )
    out += [
        "",
        "## Long pairs at six points",
        "",
        "| Seed | Arm | Full / arm | Loss vs full (pp) | 3× rule | Loss vs best (pp) | Fastest eligible depth | Fixed / arm | Strict win |",
        "|---:|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for seed, x in datasets[0][1].items():
        for arm in ("grad", "prefix"):
            v = compare(x["runs"], arm, 0.06)
            out.append(
                f"| {seed} | {arm} | {v['ratio']:.3f}× | {100 * v['loss']:+.3f} | {v['three']} | {100 * v['gap']:+.3f} | {v['fast']} | {v['speed']:.3f}× | {v['strict']} |"
            )
    out += [
        "",
        "A wider allowance also admits faster compact models. Each fixed control is compared at its own export depth. A change in the pass criterion cannot change the measured BPB or time to a previously specified common checkpoint target.",
        "",
        "The [32M study](README.md) used 100.66 million real tokens per arm. The [297M](../gradient/code.md) and [1.024B](../gradient/billion.md) studies used approximately 1.97 and 1.31 million. Hardware, architecture, packing, datasets and update counts differ. These comparisons describe each workload separately. They do not measure scaling at matched exposure or the quality of generated code.",
    ]
    out += [
        "",
        "## Planning a longer check",
        "",
        "A packed 100,663,296-target run with batch 8 and 128 targets per row would take 98,304 updates per arm. As a sensitivity calculation, hold the measured average update seconds per arm on RTX A6000 constant. Multiply each recorded update clock by 98,304 divided by its measured step count, sum across seeds and divide by 3,600. Use the archived [hardware screen quote](quotes.json) only as an example hourly price.",
        "",
        "| Model | Update multiplier | Full only, GPU h per seed | Ten arms, three seeds, GPU h | Illustrative update USD |",
        "|---|---:|---:|---:|---:|",
    ]
    rate = json.loads((root / "quotes.json").read_text())["rtx_a6000"]
    for name, data in datasets[1:]:
        rows = [x["runs"] for x in data.values()]
        full = max(early.controls(rows[0]), key=int)
        steps = rows[0][full]["curve"][-1]["step"]
        scale = 98304 / steps
        hours = scale * sum(v["updates"] for r in rows for v in r.values()) / 3600
        ref = scale * sum(r[full]["updates"] for r in rows) / 3600 / len(rows)
        out.append(
            f"| {name} | {scale:g}× | {ref:.3f} | {hours:.3f} | {rate * hours:.2f} |"
        )
    out += [
        "",
        "No additional jobs are included here. This extrapolation excludes checking, export, shared startup and failures. Packing, batch size, hardware utilization, graph reuse and the relative weight of the last full updates can change throughput. These numbers should not be used as a spending cap or interpreted as evidence about future quality.",
        "",
        "Before a longer study, freeze the allowance and a joint target on separate development data. Benchmark the packed workload and batch size at the new width. Include independently tuned fixed depths and a simple prefix control. Compare on fresh paired seeds in alternating order and keep a separate file split for the locked recipes. A 100M-target pass on 1.024B parameters would still expose the model to about 0.098 targets per parameter. Longer horizons and direct tests of executable code remain necessary to assess production use.",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    print(render(Path(sys.argv[1])))
