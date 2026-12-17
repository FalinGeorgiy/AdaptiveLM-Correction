"""Fresh-seed execution and controller evidence. Rebuild without torch."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import small_plan as p
from research import CRIT
from small_compare import evidence
from small_report import audit, digest
from stream_report import require

SEEDS = (782903, 468701, 953021)


def check_job(root, name):
    job = json.loads((root / (name + ".json")).read_bytes())
    require(
        job["state"] == "succeeded"
        and job["exit"] == 0
        and job["gpu"] == "rtx_a6000"
        and job["timeout"] == 600
        and digest(job["digest"])
        and 0 <= job["cost"] <= 0.15,
        "Job metadata mismatch",
    )
    return job


def paired_interval(ratios):
    require(
        len(ratios) in CRIT and all(0 < x < math.inf for x in ratios), "Invalid pairs"
    )
    logs = list(map(math.log, ratios))
    m = mean(logs)
    h = CRIT[len(logs)] * stdev(logs) / math.sqrt(len(logs))
    return math.exp(m), math.exp(m - h), math.exp(m + h)


def pair(root, seed):
    stem = f"repeat-{seed}"
    order = p.BACKENDS if seed == SEEDS[1] else p.BACKENDS[::-1]
    cfg, info, runs = audit((root / f"{stem}.log").read_text(), order, seed=seed)
    require(
        digest(info["order"]) and cfg["gpu"] == "NVIDIA RTX A6000",
        "Invalid device or stream",
    )
    job = check_job(root, stem)
    by_name = dict(zip(order, runs, strict=True))
    a, b = by_name["eager"], by_name["graph"]
    return dict(
        seed=seed,
        first=order[0],
        job=job,
        info=info,
        cfg=cfg,
        eager=a,
        graph=b,
        match=evidence(a, b),
        ratio=a["end"]["total"] / b["end"]["total"],
    )


def read_pairs(root):
    pairs = [pair(root, seed) for seed in SEEDS]
    require(
        len({r["graph"]["initial"] for r in pairs}) == len(SEEDS)
        and len({r["info"]["order"] for r in pairs}) == len(SEEDS),
        "Duplicate weights or stream",
    )
    return pairs


def hit_time(run):
    return f"{run['hit']['ready']:.3f}" if run["hit"] else "miss"


def render(pairs):
    out = [
        "# Fresh full-depth execution pairs",
        "",
        "1,399,104 parameters, 6,144 updates and 50,331,648 byte predictions per pass. Compare eager CUDA with graph replay on the same RTX A6000 allocation within each pair. A new initialization and permutation of complete batches are shared by both arms of each seed. The earlier pilot is excluded.",
        "",
        "| Seed | First | Eager pass s | Graph pass s | Ratio | Eager target s | Graph target s | Final weights |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in pairs:
        a, b = row["eager"], row["graph"]
        match = "equal" if row["match"]["final"] else "different"
        out.append(
            f"| [{row['seed']}](repeat-{row['seed']}.log) | {row['first']} | {a['end']['total']:.3f} | {b['end']['total']:.3f} | {row['ratio']:.3f}× | {hit_time(a)} | {hit_time(b)} | {match} |"
        )
    mid, lo, hi = paired_interval([r["ratio"] for r in pairs])
    out.extend(
        [
            "",
            f"Geometric mean pass ratio {mid:.3f}×. Descriptive 95% Student interval on paired log ratios [{lo:.3f}, {hi:.3f}]×. The unit is a paired seed, n = {len(pairs)}. With three seeds the interval is unstable and the order split is unbalanced. No token-level significance test.",
            "",
            "![Verified pass times by seed](pairs.svg)",
            "",
            "| Seed | Final BPB eager / graph | Final accuracy eager / graph | Train matches | BPB matches | Accuracy matches | Target step and hash | Peak MiB eager / graph |",
            "|---:|---|---|---:|---:|---:|---|---:|",
        ]
    )
    targets = []
    for row in pairs:
        a, b = row["eager"], row["graph"]
        u, v = a["curve"][-1], b["curve"][-1]
        m = row["match"]
        verdict = {None: "n/a", True: "equal", False: "different"}[m["target"]]
        out.append(
            f"| {row['seed']} | {u['bpb']:.6f} / {v['bpb']:.6f} | {100 * u['accuracy']:.3f}% / {100 * v['accuracy']:.3f}% | {m['train']}/24 | {m['bpb']}/24 | {m['accuracy']}/24 | {verdict} | {a['end']['peak'] / 2**20:.1f} / {b['end']['peak'] / 2**20:.1f} |"
        )
        if a["hit"] and b["hit"]:
            targets.append(
                f"{row['seed']} ({a['hit']['ready'] / b['hit']['ready']:.3f}×)"
            )
    case = ", ".join(targets) or "none"
    out.extend(
        [
            "",
            f"Joint target of ≤ 1.65 BPB and ≥ 69% accuracy achieved by both arms in {len(targets)} pairs. Paired target ratios by seed are {case}. Misses have no time ratio. No replacement of missing times or pooling of only the successes into an overall target estimate.",
            "",
            f"Service cost USD {sum(x['job']['cost'] for x in pairs):.6f} before promotions. In-arm times include capture, training, checks, checkpoint writing, loading and rescoring. Shared startup, data preparation and discarded warm-up are excluded.",
            "",
            "The comparison isolates execution, with full depth throughout. It says nothing about the merit of changing depth. Data are development only. No ordinary full-depth tuning or independent endpoint tests here.",
            "",
            "[Protocol](../../replay_protocol.md) · [Paired runner](../../replay_pair.py)",
        ]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    print(render(read_pairs(ap.parse_args().root)))
