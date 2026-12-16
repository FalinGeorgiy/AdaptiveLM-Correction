"""Recompute the aggregate statistics from the benchmark logs using the standard library."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ARMS = ("full", "short", "adaptive", "unscaled", "combined")
VARIANTS = ("adaptive", "shift", "project", "transport", "unscaled", "combined")
LIMIT = 0.03


def read(path):
    return json.loads(path.read_text())


def first_event(r, goal):
    return next((e for e in r["epochs"] if e["valid"]["bpb"] <= goal), None)


def first_hit(r, goal):
    e = first_event(r, goal)
    return None if e is None else e["elapsed_s"]


def block_tokens(epochs, config, steps_per_epoch):
    """Training positions that actually pass through each Transformer block.

    The auxiliary forward-only gate probe, validation, head and optimizer are excluded.
    """
    prefix = config["split"]
    tail = config["layers"] - prefix
    positions = steps_per_epoch * config["batch"] * config["context"]
    count = sum((tail + prefix * e["fresh_fraction"]) * positions for e in epochs)
    return int(count)


def comparison(data, arm, ref):
    a = [s["arms"][arm] for s in data]
    b = [s["arms"][ref] for s in data]
    both = [
        (i["hit_s"], j["hit_s"])
        for i, j in zip(a, b, strict=True)
        if i["hit_s"] is not None and j["hit_s"] is not None
    ]
    return dict(
        pairs=len(a),
        both_hit=len(both),
        wins_both_hit=sum(t < u for t, u in both),
        only_candidate=sum(
            i["hit_s"] is not None and j["hit_s"] is None
            for i, j in zip(a, b, strict=True)
        ),
        only_reference=sum(
            i["hit_s"] is None and j["hit_s"] is not None
            for i, j in zip(a, b, strict=True)
        ),
        earlier_finish=sum(
            i["seconds"] < j["seconds"] for i, j in zip(a, b, strict=True)
        ),
        lower_bpb=sum(i["test_bpb"] < j["test_bpb"] for i, j in zip(a, b, strict=True)),
        mean_delta_bpb=mean(
            i["test_bpb"] - j["test_bpb"] for i, j in zip(a, b, strict=True)
        ),
    )


def summarize(data, names=ARMS):
    summary = {}
    base = median(r["arms"]["full"]["seconds"] for r in data)
    for name in names:
        a = [r["arms"][name] for r in data]
        t = median(r["seconds"] for r in a)
        hits = [r["hit_s"] for r in a if r["hit_s"] is not None]
        summary[name] = dict(
            median_s=t,
            ratio=base / t,
            saved_pct=(1 - t / base) * 100,
            mean_bpb=mean(r["test_bpb"] for r in a),
            mean_delta=mean(r["delta"] for r in a),
            mean_accuracy=mean(r["accuracy"] for r in a),
            hits=len(hits),
            hit_s=median(hits) if len(hits) == len(a) else None,
            within_limit=sum(r["delta"] <= LIMIT for r in a),
            lower_fraction=mean(r["fraction"] for r in a),
            times=[r["seconds"] for r in a],
            cache_mib=max(r["cache_mib"] for r in a),
            history_mib=max(r["history_mib"] for r in a),
            median_peak_mib=median(r["peak_mib"] for r in a),
        )
    return summary


def timing(root, meta):
    followup = "warm_by_arm" in meta
    names = ("full", "early", "late") if followup else ARMS
    expected_seeds = (
        {614, 615, 616, 624, 625, 626} if followup else {611, 612, 613, 621, 622, 623}
    )
    if set(map(int, meta["orders"])) != expected_seeds:
        raise ValueError("Missing or unexpected seeds")
    data = []
    for seed, arms in meta["orders"].items():
        if set(arms) != set(names) or len(arms) != len(names):
            raise ValueError("Incomplete paired design")
        runs = {n: read(root / "runs" / f"{seed}-{n}.json") for n in arms}
        ref = runs["full"]
        target = min(e["valid"]["bpb"] for e in ref["epochs"]) + LIMIT
        entry = dict(seed=int(seed), split=ref["split"], goal=target, arms={})
        for n, r in runs.items():
            if (
                r["init"] != ref["init"]
                or r["seed"] != int(seed)
                or r["method"] != n
                or r["split"] != ref["split"]
            ):
                raise ValueError("Broken pair")
            if followup and (
                r["warm"] != meta["warm_by_arm"][n]
                or r["warm"] != (6 if n == "late" else 3)
            ):
                raise ValueError("Different cache start")
            if (
                r["steps"] != (80 if n == "short" else 96)
                or len(r["epochs"]) != r["steps"] // 8
            ):
                raise ValueError("Incomplete training")
            if r["audits"]:
                raise ValueError("Audit mixed into timing")
            if n not in ("full", "short") and (
                not r.get("first_partial_changed")
                or not all(r["first_partial_changed"].values())
            ):
                raise ValueError("Layer did not change")
            epochs = r["epochs"]
            if n != "short":
                warm = r["warm"] if followup else meta["config"]["warm"]
                if any(e["fresh_fraction"] != 1 for e in epochs[:warm]):
                    raise ValueError("Early cache use")
                if (
                    max(
                        abs(x["valid"]["bpb"] - y["valid"]["bpb"])
                        for x, y in zip(
                            epochs[:warm], ref["epochs"][:warm], strict=True
                        )
                    )
                    > 1e-5
                ):
                    raise ValueError("Different warm-up")
            event = first_event(r, target)
            if any(
                e["epoch"] != i or e["fresh_fraction"] not in (0.25, 0.5, 1)
                for i, e in enumerate(epochs, 1)
            ):
                raise ValueError("Invalid training trace")
            count = r["steps"] // len(epochs)
            entry["arms"][n] = dict(
                hit_epoch=None if event is None else event["epoch"],
                block_tokens=block_tokens(epochs, meta["config"], count),
                hit_block_tokens=None
                if event is None
                else block_tokens(epochs[: event["epoch"]], meta["config"], count),
                seconds=r["elapsed_s"],
                hit_s=first_hit(r, target),
                best_valid=min(e["valid"]["bpb"] for e in epochs),
                final_valid=epochs[-1]["valid"]["bpb"],
                test_bpb=r["test"]["bpb"],
                delta=r["test"]["bpb"] - ref["test"]["bpb"],
                accuracy=r["test"]["accuracy"],
                fraction=mean(e["fresh_fraction"] for e in epochs),
                cache_mib=max(e["cache_bytes"] for e in epochs) / 2**20,
                history_mib=max(e["history_bytes"] for e in epochs) / 2**20,
                peak_mib=r["peak_mlx_bytes"] / 2**20,
            )
        data.append(entry)
    splits = {
        k: summarize([r for r in data if r["split"] == k], names) for k in ("a", "b")
    }
    comparison_grid = {
        a: {b: comparison(data, a, b) for b in names if b != a} for a in names
    }
    passes = {
        name: all(
            s[name]["hit_s"] is not None
            and s[name]["hit_s"] < s["full"]["hit_s"]
            and s[name]["mean_delta"] <= LIMIT
            for s in splits.values()
        )
        for name in names
        if name != "full"
    }
    return dict(
        splits=splits, pairs=data, comparisons=comparison_grid, practical_win=passes
    )


def mechanism(root, meta):
    by_seed = {}
    all_rows = []
    gaps = []
    for seed in meta["orders"]:
        record = read(root / "audit" / (str(seed) + ".json"))
        if not record["same_schedule"]:
            raise ValueError(f"Different audit route: {seed}")
        rows = record["audits"]
        gaps.append(record["max_valid_gap"])
        if not rows:
            raise ValueError("Missing audit observations")
        by_seed[seed] = {
            name: median(x[name]["all"]["relative_l2"] for x in rows)
            for name in VARIANTS
        }
        all_rows.extend(rows)
    stats = {}
    for name in VARIANTS:
        stats[name] = {}
        for part in ("all", "prefix", "tail"):
            err = [r[name][part]["relative_l2"] for r in all_rows]
            cos = [r[name][part]["cosine"] for r in all_rows]
            stats[name][part] = dict(
                median_l2=median(err),
                max_l2=max(err),
                median_cos=median(cos),
                min_cos=min(cos),
                better_than_cache=sum(
                    r[name][part]["relative_l2"] < r["adaptive"][part]["relative_l2"]
                    for r in all_rows
                ),
            )
    hidden = {
        name: median(r["hidden_relative_l2"][name] for r in all_rows)
        for name in ("adaptive", "shift", "project")
    }
    return dict(
        n=len(all_rows),
        by_seed=by_seed,
        stats=stats,
        hidden=hidden,
        max_replay_valid_gap=max(gaps),
        weight_projection_better=sum(
            r["combined"]["all"]["relative_l2"] < r["unscaled"]["all"]["relative_l2"]
            for r in all_rows
        ),
    )


def analyze(root, include_audits=True):
    meta = read(root / "manifest.json")
    for f, sha in meta["sources"].items():
        if hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed source {f}")
    out = timing(root, meta)
    if include_audits and "warm_by_arm" not in meta:
        out["mechanism"] = mechanism(root, meta)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--timing-only", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            analyze(args.folder, not args.timing_only), indent=2, allow_nan=False
        )
    )
