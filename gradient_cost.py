"""Measured cost decomposition for the fixed, sparse and gradient comparisons."""

import argparse
from pathlib import Path
from statistics import median

import gradient_plan as g
from gradient_report import LABEL, best, read_all
from stream_report import require


def parts(v):
    exported = sum(pt["elapsed"] - pt["fit"] for pt in v["curve"] if pt["sha"])
    other = v["total"] - v["updates"] - exported
    require(other >= 0 and exported > 0, "Invalid clock parts")
    return v["updates"], exported, other


def economics(v, ref):
    work, check, other = parts(v)
    work_ref, check_ref, other_ref = parts(ref)
    return dict(
        pass_gap=v["total"] - ref["total"],
        update_gap=work - work_ref,
        export_gap=check - check_ref,
        other_gap=other - other_ref,
        reduced_ratio=(ref["total"] - check_ref) / (v["total"] - check),
        cut=max(0, (v["total"] - ref["total"]) / work),
    )


def render(groups):
    out = [
        "# What limits the gradient policy?",
        "",
        "Exploratory accounting for the frozen runs. The primary metric remains elapsed time through both verified exports. A positive time difference means the gradient arm took longer.",
        "",
        "## Nominal depth",
        "",
        "For N updates with F full updates, k sparse blocks and d full blocks, mean training depth is k + (d − k)F/N. Here F = N × 16/256 + 128. This counts block calls. It does not include evaluation, the output head, padding, device utilization, controller latency or model saving.",
        "",
        "| Model | Sparse depth | Full depth | Full steps | Mean depth | Block calls vs fixed 4 | Block calls vs full |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, ts in groups.items():
        _, d, _, n, k, *_ = g.SIZES[size]
        full = n // g.PERIOD * g.PULSE + g.FINISH
        mean = k + (d - k) * full / n
        require(
            all(sum(t["runs"]["grad"]["counts"]) == n * mean for t in ts.values()),
            "Work mismatch",
        )
        out.append(
            f"| {size} | {k} | {d} | {full} | {mean:.4f} | {mean / 4:.3f}× | {mean / d:.3f}× |"
        )
    out += [
        "",
        "At 20 blocks and 2,048 updates, matching the block count of fixed four with two sparse blocks would require at most 227 full updates. The policy spends 256. Even without switching overhead its average is 4.25 blocks. It needs a quality advantage over four or higher throughput per block to justify that work. A two-layer route cannot beat a qualifying fixed two in block count if any full updates are required.",
        "",
        "## Direct comparison with the fastest eligible fixed model",
        "",
        "Each row subtracts the matching fixed model's intervals from the gradient policy's intervals. Updates include graph warm-up, capture, moment snapshots and decisions. The export interval includes counter checks, weight transfer, hashing, writing, clearing, reloading, bitwise comparison and rescoring. Other time includes the common-copy check, regular development scores, graph management outside training and logging.",
        "",
        "| Model | Seed | Reference | Δ pass s | Δ updates s | Δ export s | Δ other s | Ratio excluding both export intervals | Update cut to tie |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size, ts in groups.items():
        for seed, t in ts.items():
            r = t["runs"]
            k = best(r)
            c = economics(r["grad"], r[k])
            out.append(
                f"| {size} | {seed} | {k} | {c['pass_gap']:+.3f} | {c['update_gap']:+.3f} | {c['export_gap']:+.3f} | {c['other_gap']:+.3f} | {c['reduced_ratio']:.3f}× | {100 * c['cut']:.2f}% |"
            )
    out += [
        "",
        "The counterfactual ratio subtracts the measured export intervals on both sides. A ratio above one means the gradient policy took less remaining time. It does not predict what removing checkpointing would do to execution. The last column is max(0, T_grad − T_fixed) / training_update_time_grad. A value above 100% means even removing all update time would not close the gap if all other costs were unchanged. A tie still needs the required quality.",
        "",
        "## All time components",
        "",
        "Medians are calculated separately within each model size. Reported peak memory includes the shared GPU base. The model exported by grad and prefix is always full size. Compact fixed models save only their retained weights. This is a material difference if the deployment requires the full number of blocks.",
        "",
        "| Model | Arm | Mean training depth | Updates s | Export s | Other s | Pass s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for size, ts in groups.items():
        for k in g.fixed(size) + ("prefix", "grad"):
            rows = [t["runs"][k] for t in ts.values()]
            comps = [median(col) for col in zip(*(parts(r) for r in rows), strict=True)]
            dep = sum(rows[0]["counts"]) / g.SIZES[size][3]
            out.append(
                f"| {size} | {k} | {dep:.3f} | {comps[0]:.3f} | {comps[1]:.3f} | {comps[2]:.3f} | {median(r['total'] for r in rows):.3f} |"
            )
    out += [
        "",
        "## Selection stability",
        "",
        "Each row is one training run. Masks describe sparse updates only. Layers are numbered from one. The anchor layer is always present. High gradient agreement may reflect the most recently active path. It does not directly measure the gain from replacing a block.",
        "",
        "| Model | Seed | Periods | Changes | Distinct masks | Modal sparse mask | Uses |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    from collections import Counter

    for size, ts in groups.items():
        for seed, t in ts.items():
            choices = [tuple(q["route"]) for q in t["runs"]["grad"]["curve"]]
            freq = Counter(choices)
            mask, count = freq.most_common(1)[0]
            out.append(
                f"| {size} | {seed} | {len(choices)} | {sum(a != b for a, b in zip(choices, choices[1:]))} | {len(freq)} | {', '.join(str(i + 1) for i in mask)} | {count} |"
            )
    fee = sum(t["job"]["cost"] for ts in groups.values() for t in ts.values())
    out += [
        "",
        f"Total reported charge for the completed allocations was USD {fee:.6f} before promotions. Shared overhead is billed even when it falls outside the per-arm clocks.",
        "",
        " · ".join(f"[{LABEL[size]}]({size}.md)" for size in groups),
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    print(render({size: read_all(args.root, size) for size in g.SIZES}))
