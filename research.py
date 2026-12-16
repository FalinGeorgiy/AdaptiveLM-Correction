"""Rebuild paired contrasts and run-level audit tables from the original evidence."""

import argparse
import csv
import io
import itertools
import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median, stdev, variance

from research_plot import chart

ROOT = Path(__file__).parent
STUDIES = {
    "results": "50f859b",
    "delayed": "50f859b",
    "sampling": "b4f4a3d",
    "counts": "7d57dcc",
    "counts/repeat": "8b67ebb",
    "contexts/m1": "6ff7733",
    "contexts/t4": "6ff7733",
    "contexts/wide": "d9b1014",
    "contexts/optimizers": "d5fd338",
    "contexts/growth": "2df92b6",
    "contexts/replication": "7a68462",
}
# t(0.975, n-1), keyed by number of blocks
CRIT = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445, 6: 2.570582, 10: 2.262157}
SMALL = 1268736
LARGE = 113849856
ARM_ORDER = [
    "full",
    "adaptive",
    "short",
    "unscaled",
    "combined",
    "early",
    "late",
    "uniform",
    "balanced",
    "count",
    "direct",
    "random-adamw",
    "adaptive-adamw",
    "random-muon",
    "adaptive-muon",
    "wide",
    "wide-auto",
    "grow",
    "grow-auto",
    "context",
]


def read(path):
    return json.loads((ROOT / path).read_bytes())


def groups(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def params(d, layers):
    return layers * (12 * d * d + 9 * d) + 642 * d


def forward(d, layers):
    # Dense projection products, output head and full QK/AV at T=128.
    return layers * (24 * d * d + 4 * 128 * d) + 512 * d


def costs(r, c):
    d, layers = c["width"], c["layers"]
    base = forward(d, layers)
    small = forward(128, 6)
    train = flops = nd = 0
    trace = []
    for e in r["epochs"]:
        n = e.get("targets", 32768) if e["epoch"] else 0
        low = r.get("compact_steps", 0) * 4096
        frac = 1 - (1 - e.get("fresh_fraction", 1)) * c["split"] / layers
        effective = base - (1 - frac) * (base - 512 * d)
        train += n
        nd += 6 * ((n - low) * params(d, layers) * frac + low * SMALL)
        flops += 3 * ((n - low) * effective + low * small) + 12288 * base
        if low:
            flops += 256 * (base + small)
        for t in r.get("calibration", []):
            flops += 2048 * (small if t["step"] <= r.get("compact_steps", 0) else base)
        trace.append(
            dict(
                epoch=e["epoch"],
                seconds=e["elapsed_s"],
                targets=train,
                model_TF=flops / 1e12,
                valid_bpb=e["valid"]["bpb"],
                valid_pct=e["valid"]["accuracy"] * 100,
            )
        )
    return trace, nd / 1e12


def pareto(rows, keys):
    """Minimize each component, requiring at least one strict improvement."""

    def dominates(a, b):
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)

    return [int(not any(dominates(q, r) for q in rows)) for r in rows]


def arm_info(mode):
    if mode.startswith("grow"):
        return "three-byte + growth"
    if mode == "count":
        return "two-byte"
    if mode in ("direct", "context", "wide", "wide-auto") or mode.startswith(
        "adaptive-"
    ):
        return "three-byte"
    return "random"


def collect():
    records, curves = [], []
    datasets = read("contexts/growth/manifest.json")["datasets"]
    for study, version in STUDIES.items():
        folder = Path(study)
        meta = read(folder / "manifest.json")
        for part, hashes in meta["datasets"].items():
            if hashes != datasets[part]:
                raise ValueError("Dataset mismatch")
        if {p.stem for p in (ROOT / folder / "runs").glob("*.json")} != {
            f"{s}-{a}" for s, arms in meta["orders"].items() for a in arms
        }:
            raise ValueError(f"Unexpected runs in {study}")
        for seed, arms in meta["orders"].items():
            block = []
            for pos, mode in enumerate(arms, 1):
                r = read(folder / "runs" / f"{seed}-{mode}.json")
                c = meta["configs"][mode] if "configs" in meta else meta["config"]
                for name, expected in (
                    (r["test"], 16384),
                    *((e["valid"], 12288) for e in r["epochs"]),
                ):
                    if name["tokens"] != expected or not (
                        0 <= name["accuracy"] <= 1 and 0 <= name["bpb"] < math.inf
                    ):
                        raise ValueError(f"Bad quality record in {study}")
                if not 0 < r["elapsed_s"] < math.inf or not 0 < r["peak_mlx_bytes"]:
                    raise ValueError("Invalid resource measurements")
                d, layers = c["width"], c["layers"]
                n = params(d, layers)
                if (r["seed"], r["method"], r.get("parameters", n)) != (
                    int(seed),
                    mode,
                    n,
                ):
                    raise ValueError("Run identity")
                end = r["epochs"][-1]
                if (
                    r["test"]["tokens"] != 16384
                    or end["valid"]["tokens"] != 12288
                    or r["steps"] != 8 * end["epoch"]
                ):
                    raise ValueError("Budget mismatch")
                trace, nd = costs(r, c)
                ids = dict(study=study, split=r["split"], seed=int(seed), arm=mode)
                curves.extend({**ids, **e} for e in trace)
                t = r["elapsed_s"]
                acc = 100 * r["test"]["accuracy"]
                loss = r["test"]["bpb"]
                tf = trace[-1]["model_TF"]
                ns_tf = (
                    (60 * 5 * d**3 * layers * r["steps"] / 1e12)
                    if mode.endswith("-muon")
                    else 0
                )
                tf += ns_tf
                peak = r["peak_mlx_bytes"] / 2**30
                auto = [a["peak"] for a in r.get("calibration", [])]
                muon = mode.endswith("-muon")
                row = dict(
                    **ids,
                    position=pos,
                    source=version,
                    device=meta["hardware"],
                    width=d,
                    blocks=layers,
                    parameters=n,
                    compact_steps=r.get("compact_steps", 0),
                    steps=r["steps"],
                    epochs=end["epoch"],
                    gradient_targets=trace[-1]["targets"],
                    init=arm_info(mode),
                    optimizer="none"
                    if not r["steps"]
                    else "Muon+AdamW"
                    if muon
                    else "AdamW",
                    adam_peak=auto[-1] if auto else c["lr"],
                    compact_peak=(auto[0] if auto else c["lr"])
                    if r.get("compact_steps")
                    else None,
                    muon_peak=0.006 if muon else None,
                    seconds=t,
                    build_s=r.get("build_s"),
                    switch_s=r.get("switch_s"),
                    peak_GiB=peak,
                    valid_bpb=end["valid"]["bpb"],
                    valid_pct=end["valid"]["accuracy"] * 100,
                    best_valid=min(e["valid_bpb"] for e in trace),
                    test_bpb=loss,
                    accuracy_pct=acc,
                    products_TF=tf,
                    ns_TF=ns_tf,
                    model_TF=trace[-1]["model_TF"],
                    train_6ND_TF=nd,
                    info_per_s=(8 - loss) / t,
                    info_per_TF=(8 - loss) / tf,
                    device_h=t / 3600,
                )
                block.append((row, trace, r))
            if len({a["split"] for a, _, _ in block}) != 1:
                raise ValueError("Mixed split")
            if study.endswith("replication"):
                check_replication(block)
            ref = next((x for x, _, _ in block if x["arm"] == "full"), None)
            threshold = ref["best_valid"] + 0.03 if ref else None
            for row, trace, _ in block:
                hit = next(
                    (
                        e
                        for e in trace
                        if threshold is not None and e["valid_bpb"] <= threshold
                    ),
                    {},
                )
                row.update(
                    target=threshold,
                    hit_epoch=hit.get("epoch"),
                    hit_s=hit.get("seconds"),
                    hit_model_TF=hit.get("model_TF"),
                )
                records.append(row)
    return records, curves


def check_replication(block):
    rows = [raw for _, _, raw in block]
    if {r["method"] for r in rows} != {"context", "wide-auto", "grow"} or len(
        {r["epochs"][0]["order"] for r in rows}
    ) != 1:
        raise ValueError("Mismatched replication")
    wide, grow = [
        next(x for x in rows if x["method"] == m) for m in ("wide-auto", "grow")
    ]
    if (
        wide["base_init"] != grow["base_init"]
        or grow["compact_steps"] != 7
        or grow["max_logit_gap"] > 0.005
        or grow["min_new_output_max"] <= 0
        or len(wide["calibration"]) != 1
    ):
        raise ValueError("Invalid replication")


@lru_cache(None)
def draws(n):
    if n <= 4:
        return list(itertools.product(range(n), repeat=n))
    rng = random.Random(137)
    return [rng.choices(range(n), k=n) for _ in range(20000)]


def interval(xs, log=False):
    """Arithmetic mean on the analysis scale. Exponentiate both bounds for ratios."""
    n = len(xs)
    center = mean(xs)
    transform = math.exp if log else float
    result = dict(
        estimate=transform(center),
        sd=None,
        t_low=None,
        t_high=None,
        boot_low=None,
        boot_high=None,
    )
    if n > 1:
        sd = stdev(xs)
        margin = CRIT[n] * sd / math.sqrt(n)
        boot = sorted(sum(xs[i] for i in idx) / n for idx in draws(n))
        result.update(
            sd=sd,
            t_low=transform(center - margin),
            t_high=transform(center + margin),
            boot_low=transform(boot[math.ceil(0.025 * len(boot)) - 1]),
            boot_high=transform(boot[math.ceil(0.975 * len(boot)) - 1]),
        )
    return result


def randomization(log_ratios, grow_first):
    """Under a sharp timing null, retain period times and reassign five grow-first slots."""
    n = len(log_ratios)
    if n != 10 or len(grow_first) != 10 or sum(grow_first) != 5:
        raise ValueError("Unbalanced design")
    fixed = [
        x if first else -x for x, first in zip(log_ratios, grow_first, strict=True)
    ]
    observed = abs(sum(log_ratios))
    return (
        sum(
            abs(sum(x if j in selection else -x for j, x in enumerate(fixed)))
            >= observed - 1e-12
            for selection in itertools.combinations(range(10), 5)
        )
        / 252
    )


def mean_or_none(values):
    values = list(values)
    return mean(values) if values else None


def contrasts(records):
    pairs = []
    for (study, part, seed), v in groups(records, "study", "split", "seed").items():
        for a, b in itertools.combinations(
            sorted(v, key=lambda x: ARM_ORDER.index(x["arm"])), 2
        ):

            def delta(key):
                return b[key] - a[key]

            pairs.append(
                dict(
                    study=study,
                    split=part,
                    seed=seed,
                    reference=a["arm"],
                    candidate=b["arm"],
                    candidate_first=int(b["position"] < a["position"]),
                    delta_pp=delta("accuracy_pct"),
                    relative_acc_pct=100 * delta("accuracy_pct") / a["accuracy_pct"],
                    delta_bpb=delta("test_bpb"),
                    relative_bpb_pct=100 * delta("test_bpb") / a["test_bpb"],
                    delta_valid=delta("valid_bpb"),
                    speed=a["seconds"] / b["seconds"],
                    saved_s=-delta("seconds"),
                    saved_h=-delta("seconds") / 3600,
                    saved_pct=-100 * delta("seconds") / a["seconds"],
                    saved_GiB=-delta("peak_GiB"),
                    saved_model_TF=-delta("model_TF"),
                    saved_products_TF=-delta("products_TF"),
                    compute_ratio=a["products_TF"] / b["products_TF"],
                    delta_info_s=delta("info_per_s"),
                    delta_info_TF=delta("info_per_TF"),
                    hit_ratio=a["hit_s"] / b["hit_s"]
                    if a["hit_s"] and b["hit_s"]
                    else None,
                    strict=int(
                        delta("seconds") < 0
                        and delta("test_bpb") <= 0
                        and delta("valid_bpb") <= 0
                        and delta("accuracy_pct") >= 0
                    ),
                )
            )
    stats = []
    for (study, part, a, b), rows in groups(
        pairs, "study", "split", "reference", "candidate"
    ).items():
        for metric in (
            "speed",
            "delta_valid",
            "delta_bpb",
            "delta_pp",
            "relative_acc_pct",
            "saved_s",
            "saved_GiB",
            "saved_model_TF",
            "delta_info_s",
            "delta_info_TF",
        ):
            log = metric == "speed"
            x = [math.log(r[metric]) if log else r[metric] for r in rows]
            first = [r["candidate_first"] for r in rows]

            def when(k):
                m = mean_or_none(t for t, f in zip(x, first, strict=True) if f == k)
                return math.exp(m) if log and m is not None else m

            p = (
                randomization(x, first)
                if study.endswith("replication")
                and log
                and (a, b) == ("wide-auto", "grow")
                else None
            )
            stats.append(
                dict(
                    study=study,
                    split=part,
                    reference=a,
                    candidate=b,
                    n=len(x),
                    metric=metric,
                    **interval(x, log),
                    positive=sum(t > 0 for t in x),
                    negative=sum(t < 0 for t in x),
                    first_n=sum(first),
                    if_first=when(1),
                    if_later=when(0),
                    randomization_p=p,
                )
            )
    return pairs, stats


def summarize(rows):
    summaries = []
    for _, series in groups(rows, "study", "split").items():
        local = []
        for (arm,), v in groups(series, "arm").items():
            hits = [r["hit_s"] for r in v if r["hit_s"] is not None]
            item = dict(
                study=v[0]["study"],
                split=v[0]["split"],
                arm=arm,
                n=len(v),
                median_s=median(r["seconds"] for r in v),
                hits=len(hits) if v[0]["target"] else None,
                median_hit_s=median(hits) if hits else None,
            )
            for k in (
                "seconds",
                "valid_bpb",
                "test_bpb",
                "accuracy_pct",
                "peak_GiB",
                "model_TF",
                "products_TF",
                "info_per_s",
                "info_per_TF",
            ):
                vs = [r[k] for r in v]
                item[k] = mean(vs)
                if k in ("seconds", "valid_bpb", "test_bpb", "accuracy_pct"):
                    item["variance_" + k] = variance(vs) if len(vs) > 1 else None
            item["err_pct"] = 100 - item["accuracy_pct"]
            local.append(item)
        for k in ("seconds", "model_TF", "products_TF"):
            flags = pareto(local, (k, "test_bpb", "err_pct"))
            for item, flag in zip(local, flags, strict=True):
                item["pareto_" + k] = flag
        summaries += local
    return summaries


def controls(summary):
    out = []
    for study in STUDIES:
        f = ROOT / study / "controls.json"
        if not f.exists() and not study.endswith("replication"):
            continue
        src = study if f.exists() else "contexts/growth"
        for part, raw in read(src + "/controls.json").items():
            if src == "contexts/growth":
                data = raw
            elif study.startswith("counts"):
                data = {
                    m: {k: raw[k][m] for k in ["valid", "test"]}
                    for m in ("table", "initial")
                }
            else:
                data = {"table": raw}
            for control, d in data.items():
                a = d["test"]["accuracy"] * 100
                b = d["test"]["bpb"]
                for r in summary:
                    if (r["study"], r["split"]) != (study, part):
                        continue
                    out.append(
                        dict(
                            study=study,
                            split=part,
                            control=control,
                            control_source=src,
                            control_seed=d.get("seed"),
                            valid_bpb=d["valid"]["bpb"],
                            test_bpb=b,
                            accuracy_pct=a,
                            arm=r["arm"],
                            delta_valid=r["valid_bpb"] - d["valid"]["bpb"],
                            delta_bpb=r["test_bpb"] - b,
                            delta_pp=r["accuracy_pct"] - a,
                            relative_acc_pct=100 * (r["accuracy_pct"] / a - 1),
                        )
                    )
    return out


def diagnostics():
    rows = []
    for path in sorted((ROOT / "results/audit").glob("*.json")):
        data = read(path)
        for snap in data["audits"]:
            for mode in (
                "adaptive",
                "shift",
                "project",
                "transport",
                "unscaled",
                "combined",
            ):
                rows.append(
                    dict(
                        seed=data["seed"],
                        epoch=snap["epoch"],
                        fresh=snap["n"],
                        mode=mode,
                        nll_gap=snap[mode]["loss_gap"],
                        **{
                            part + "_" + metric: x
                            for part in ("prefix", "tail", "all")
                            for metric, x in snap[mode][part].items()
                        },
                    )
                )
    samples = []
    for path in sorted((ROOT / "sampling/audit").glob("*.json")):
        data = read(path)
        for mode, d in data["audit"].items():
            samples.append(
                dict(
                    seed=data["seed"],
                    split=data["split"],
                    step=data["step"],
                    method=mode,
                    mean_vector_error=d["mean_gradient_error"],
                    mean_relative_l2=mean(d["errors"]),
                    **{f"omit_{i}": x for i, x in enumerate(d["errors"])},
                )
            )
    return rows, samples


def frozen():
    out = []
    for part, data in read("contexts/transfer.json")["splits"].items():
        for phase in ("valid", "test"):
            for a, b in itertools.combinations(data[phase], 2):
                out.append(
                    dict(
                        split=part,
                        phase=phase,
                        tokens=a["tokens"],
                        matches=a["matched"],
                        ref=a["mix"],
                        candidate=b["mix"],
                        ref_accuracy_pct=100 * a["accuracy"],
                        accuracy_pct=100 * b["accuracy"],
                        delta_pp=100 * (b["accuracy"] - a["accuracy"]),
                        relative_acc_pct=100 * (b["accuracy"] / a["accuracy"] - 1),
                        ref_BPT=a["bits_per_token"],
                        BPT=b["bits_per_token"],
                        delta_BPT=b["bits_per_token"] - a["bits_per_token"],
                    )
                )
    return out


def interactions(rows):
    out = []
    for (study, part, seed), v in groups(rows, "study", "split", "seed").items():
        if study.endswith("optimizers"):
            keys = ["adaptive-muon", "random-muon", "adaptive-adamw", "random-adamw"]
        elif study.endswith("growth"):
            keys = ["grow-auto", "wide-auto", "grow", "wide"]
        else:
            continue
        item = dict(study=study, split=part, seed=seed)
        for k in ("test_bpb", "accuracy_pct", "valid_bpb", "seconds"):
            a, b, c, d = [next(r[k] for r in v if r["arm"] == m) for m in keys]
            item[k] = (a - b) - (c - d)
        out.append(item)
    return out


def write_csv(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(
            {k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()}
        )
    return f.getvalue()


def interventions():
    results = []
    meta = read("contexts/first_step/manifest.json")
    for seed, arms in meta["orders"].items():
        for arm in arms:
            rec = read(f"contexts/first_step/runs/{seed}-{arm}.json")
            original = read(
                f"contexts/optimizers/runs/{seed}-{arm.removesuffix('-low')}.json"
            )
            if (
                rec["start"] != original["start"]
                or rec["order"] != original["epochs"][0]["order"]
                or rec["method"] != arm
                or rec["seed"] != int(seed)
            ):
                raise ValueError("Unmatched first step")
            values = rec["valid"]
            info = {
                f"{k}_{j}": v[j] for k, v in values.items() for j in ("accuracy", "bpb")
            }
            results.append(
                dict(
                    split=rec["split"],
                    seed=seed,
                    arm=arm,
                    lr=rec["lr"],
                    diagnostic_s=rec["diagnostic_s"],
                    peak_GiB=rec["peak_mlx_bytes"] / 2**30,
                    **info,
                    interaction_bpb=values["all"]["bpb"]
                    - values["hidden_only"]["bpb"]
                    - values["rest_only"]["bpb"]
                    + values["initial"]["bpb"],
                )
            )
    return results


def scenarios():
    result = []
    for n in (LARGE, 300_000_000, 1_000_000_000, 3_000_000_000):
        baseline = 6 * n * 32768
        staged = 6 * (n + 7 * SMALL) * 4096
        # Sensitivity only, assumed 20 targets per parameter and 100 effective TFLOP/s.
        total = 20 * n
        for frac in [28672 / total, 0.1, 0.5, 0.875]:
            ratio = 1 - frac * (1 - SMALL / n)
            hours = 6 * n * total / 1e14 / 3600
            result.append(
                dict(
                    parameters=n,
                    compact_fraction=frac,
                    eight_wide_TF=baseline / 1e12,
                    eight_grow_TF=staged / 1e12,
                    eight_ratio=baseline / staged,
                    fp32_adam_GiB=16 * n / 2**30,
                    assumed_targets=total,
                    base_EF=6 * n * total / 1e18,
                    ideal_grow_EF=6 * n * total * ratio / 1e18,
                    base_hours=hours,
                    ideal_grow_hours=hours * ratio,
                    hours_saved=hours * (1 - ratio),
                    saved_at_2_USD_h=2 * hours * (1 - ratio),
                    break_even_extra_wide_targets=total * (1 - ratio),
                )
            )
    return result


def check_subsets():
    with (ROOT / "audit/sample_size.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for part in "abc":
        for size in (32, 64, 128, 256):
            sample = [
                r for r in rows if r["split"] == part and int(r["windows"]) == size
            ]
            if sorted(x["seed"] for x in sample) != (
                [""] if size == 256 else list(map(str, range(900, 910)))
            ):
                raise ValueError("Incomplete subsamples")
            if size == 256:
                score = read("contexts/growth/controls.json")[part]["table"]["valid"]
                if abs(score["bpb"] - float(sample[0]["valid_bpb"])) > 1e-8:
                    raise ValueError("Different table")
            bpb = [float(x["valid_bpb"]) for x in sample]
            out.append(
                dict(
                    split=part,
                    windows=size,
                    n=len(sample),
                    mean_bpb=mean(bpb),
                    sd=stdev(bpb) if size < 256 else None,
                    accuracy_pct=100 * mean(float(x["valid_accuracy"]) for x in sample),
                    rank87_delta=mean(float(x["rank87_bpb"]) for x in sample)
                    - mean(bpb),
                    unused_triples=mean(float(x["unused_triples"]) for x in sample),
                )
            )
    return out


def replication_inference(pairs):
    p = [
        r
        for r in pairs
        if r["study"].endswith("replication")
        and r["reference"] == "wide-auto"
        and r["candidate"] == "grow"
    ]
    if len(p) != 10:
        raise ValueError("Missing blocks")
    xs = [r["delta_valid"] for r in p]
    signs = [x > 0 for x in xs if x != 0]
    k = min(signs.count(False), signs.count(True))
    sign_p = min(
        1.0, 2 * sum(math.comb(len(signs), i) for i in range(k + 1)) / 2 ** len(signs)
    )
    out = []
    for row in p:
        remaining = [v for v in p if v != row]
        out.append(
            dict(
                omitted=row["seed"],
                mean_delta_valid=mean(r["delta_valid"] for r in remaining),
                geo_speed=math.exp(mean(math.log(r["speed"]) for r in remaining)),
                full_sign_p=sign_p,
            )
        )
    return out


def aggregate(pairs):
    results = []
    for (study, part, a, b), rows in groups(
        pairs, "study", "split", "reference", "candidate"
    ).items():
        hits = [r["hit_ratio"] for r in rows if r["hit_ratio"] is not None]
        item = dict(
            study=study,
            split=part,
            reference=a,
            candidate=b,
            n=len(rows),
            strict_wins=sum(r["strict"] for r in rows),
            geo_speed=math.exp(mean(math.log(r["speed"]) for r in rows)),
            median_speed=median(r["speed"] for r in rows),
            paired_hits=len(hits)
            if study
            not in ("contexts/growth", "contexts/replication", "contexts/optimizers")
            else None,
            median_hit_ratio=median(hits) if hits else None,
        )
        for key in (
            "delta_pp",
            "relative_acc_pct",
            "delta_bpb",
            "relative_bpb_pct",
            "delta_valid",
            "saved_s",
            "saved_h",
            "saved_pct",
            "saved_GiB",
            "saved_model_TF",
            "saved_products_TF",
            "compute_ratio",
            "delta_info_s",
            "delta_info_TF",
        ):
            item[key] = mean(r[key] for r in rows)
        results.append(item)
    return results


def outputs():
    records, curves = collect()
    pairs, stats = contrasts(records)
    arm = summarize(records)
    grad, sample = diagnostics()
    tables = dict(
        first_step=interventions(),
        scaling=scenarios(),
        sizes=check_subsets(),
        sensitivity=replication_inference(pairs),
        runs=records,
        checkpoints=curves,
        paired=pairs,
        comparisons=aggregate(pairs),
        intervals=stats,
        arms=arm,
        controls=controls(arm),
        gradients=grad,
        omissions=sample,
        transfer=frozen(),
        interactions=interactions(records),
    )
    return {name + ".csv": write_csv(rows) for name, rows in tables.items()} | {
        "quality.svg": chart(records, curves, pairs, tables["sizes"])
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, body in outputs().items():
        path = ROOT / "audit" / name
        if args.check:
            if path.read_bytes() != body.encode():
                raise ValueError(f"Different content in {path}")
        else:
            path.write_text(body)
        print("Verified" if args.check else "Wrote", name)
