"""Measure full-width and progressive training on your own disjoint byte files."""

import argparse
import hashlib
import importlib.metadata
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median

import mlx.core as mx
import numpy as np

from count_train import WIDE
from growth_report import paired
from growth_train import fit
from horizon_bench import fit as fit_schedule
from horizon_report import first_hit
from local import windows
from model import evaluate
from suffix_init import LONG, MID


def prepare(files, limit, seed, config=WIDE):
    """Deduplicate complete rows. Keep test separate from any tuning data."""
    seen = set()
    for paths in files.values():
        for path in paths:
            info = path.stat()
            key = info.st_dev, info.st_ino
            if key in seen:
                raise ValueError("Provide separate training, validation and test files")
            seen.add(key)
    datasets = {}
    used = set()
    for part in ("train", "valid", "test"):
        rows = windows(files[part], config.context)
        unique = [bytes(row) for row in rows if bytes(row) not in used]
        used.update(unique)
        if not unique:
            raise ValueError(f"No non-overlapping windows left for {part}")
        rng = np.random.default_rng(seed)
        size = min(limit, len(unique))
        if part == "train":
            size = size // config.batch * config.batch
            if size < 2 * config.batch:
                raise ValueError(
                    f"Need at least {2 * config.batch} unique training windows"
                )
        indexes = rng.permutation(len(unique))[:size]
        datasets[part] = np.frombuffer(
            b"".join(unique[i] for i in indexes), np.uint8
        ).reshape(size, -1)
    return datasets


def compare(
    d, seed, automatic=False, config=WIDE, *, schedule=None, epochs=3, target=None
):
    if (
        schedule not in (None, "extended", "recipes")
        or epochs < 1
        or (automatic and schedule)
    ):
        raise ValueError("Invalid training schedule")
    if target is not None and (
        not schedule or not math.isfinite(target) or target <= 0
    ):
        raise ValueError("Set a positive validation target for a multi-epoch schedule")
    suffix = "-auto" if automatic else ""
    reference, candidate = "wide" + suffix, "grow" + suffix
    meta = dict(
        config=asdict(config),
        device=(
            mx.device_info().get("device_name", str(mx.default_device()))
            if mx.default_device() == mx.gpu
            else str(mx.default_device())
        ),
        mlx=importlib.metadata.version("mlx"),
        numpy=np.__version__,
        datasets={
            k: dict(rows=len(v), sha256=hashlib.sha256(v.tobytes()).hexdigest())
            for k, v in d.items()
        },
    )
    if schedule:
        reference, candidate = "wide", "late"
        meta.update(
            schedule=schedule,
            epochs=epochs,
            target_bpb=target,
            compact=asdict(LONG),
            wide_prior=asdict(MID if schedule == "recipes" else LONG),
        )
        meta["config"]["epochs"] = epochs

    def train(mode, current, warmup=False):
        train, valid = d["train"], d["valid"]
        if warmup:
            train, valid = train[: 2 * config.batch], valid[: config.batch]
        if not schedule:
            return fit(train, valid, mode, current, config)
        four = schedule == "recipes" and mode == "wide"
        steps = 2 if warmup else len(train) // config.batch * epochs
        return fit_schedule(
            train,
            valid,
            mode,
            current,
            wide=config,
            steps=steps,
            extended=not four,
            scale_only=four,
        )

    arms = [reference, candidate]
    for mode in arms:
        train(mode, seed, warmup=True)
    trials = []
    for current, order in [(seed, arms), (seed + 1, arms[::-1])]:
        logs = {}
        for mode in order:
            m, x = train(mode, current)
            x["test"] = evaluate(m, d["test"])
            del m
            logs[mode] = x
        a, b = logs[reference], logs[candidate]
        if schedule:
            if a["wide_hash"] != b["wide_hash"] or a["order"] != b["order"]:
                raise ValueError("Inconsistent initial weights or training order")
            if schedule == "extended" and a["prior_hash"] != b["prior_hash"]:
                raise ValueError("Different eight-byte initial weights")
            if target is not None:
                for x in (a, b):
                    x["first_full_width_hit"] = first_hit(x, target)
        else:
            if (
                a["base_init"] != b["base_init"]
                or a["epochs"][0]["order"] != b["epochs"][0]["order"]
            ):
                raise ValueError("Inconsistent initial weights or training order")
        trials.append(dict(seed=current, order=order, logs=logs, **paired(a, b)))
    return dict(
        metadata=meta,
        trials=trials,
        median_ratio=median(r["ratio"] for r in trials),
        wins=sum(not r["misses"] for r in trials),
    )


def show(result):
    print("Seed  Mode             Seconds   Test BPB   Test accuracy")
    for trial in result["trials"]:
        for name, x in trial["logs"].items():
            print(
                f"{trial['seed']:4d}  {name:15} {x['elapsed_s']:8.3f} {x['test']['bpb']:10.4f} {x['test']['accuracy']:14.2%}"
            )
            if "first_full_width_hit" in x:
                hit = x["first_full_width_hit"]
                print(
                    "  Full-size validation target "
                    + (
                        f"reached at step {hit['step']} in {hit['elapsed_s']:.3f} s"
                        if hit
                        else "missed"
                    )
                )
        if trial["misses"]:
            print("  Missed checks include " + ", ".join(trial["misses"]))
    print(
        f"Median wide/grow time ratio {result['median_ratio']:.2f}x. Strict wins {result['wins']}/2."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for part in ("train", "valid", "test"):
        parser.add_argument("--" + part, type=Path, required=True, nargs="+")
    parser.add_argument(
        "--limit",
        type=int,
        default=256,
        help="Maximum windows per partition (default 256)",
    )
    parser.add_argument("--seed", type=int, default=991)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--extended",
        dest="schedule",
        action="store_const",
        const="extended",
        help="Compare eight-byte full width and late growth",
    )
    group.add_argument(
        "--recipes",
        dest="schedule",
        action="store_const",
        const="recipes",
        help="Compare four-byte full width and eight-byte late growth at the same output scale",
    )
    parser.add_argument(
        "--epochs", type=int, help="Epochs for --extended or --recipes (default 3)"
    )
    parser.add_argument(
        "--target-bpb",
        type=float,
        help="Optional predefined validation target for multi-epoch schedules",
    )
    group.add_argument("--auto", action="store_true", help="Calibrate both schedules")
    parser.add_argument(
        "--out", type=Path, required=True, help="New JSON file for metrics only"
    )
    args = parser.parse_args()
    if not args.schedule and (args.epochs is not None or args.target_bpb is not None):
        parser.error("--epochs and --target-bpb require --extended or --recipes")
    if args.epochs is not None and args.epochs < 1:
        parser.error("Use a positive number of epochs")
    if args.target_bpb is not None and not 0 < args.target_bpb < math.inf:
        parser.error("Use a positive finite target")
    if args.out.exists():
        parser.error("Choose a new results file")
    if not 0 <= args.seed < 2**32 - 1 or args.limit < 64:
        parser.error("Need 0 <= seed < 4294967295 and limit >= 64")
    files = {part: getattr(args, part) for part in ("train", "valid", "test")}
    try:
        data = prepare(files, args.limit, args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(256 * 1024**2)
    result = compare(
        data,
        args.seed,
        args.auto,
        schedule=args.schedule,
        epochs=args.epochs or 3,
        target=args.target_bpb,
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    show(result)


if __name__ == "__main__":
    main()
