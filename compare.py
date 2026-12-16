"""Measure full-width and progressive training on your own disjoint byte files."""

import argparse
import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import mlx.core as mx
import numpy as np

from count_train import WIDE
from growth_report import paired
from growth_train import fit
from local import windows
from model import evaluate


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


def compare(d, seed, automatic=False, config=WIDE):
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
    arms = [reference, candidate]
    for mode in arms:
        fit(
            d["train"][: 2 * config.batch],
            d["valid"][: config.batch],
            mode,
            seed,
            config,
        )
    trials = []
    for current, order in [(seed, arms), (seed + 1, arms[::-1])]:
        logs = {}
        for mode in order:
            m, x = fit(d["train"], d["valid"], mode, current, config)
            x["test"] = evaluate(m, d["test"])
            del m
            logs[mode] = x
        a, b = logs[reference], logs[candidate]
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
    parser.add_argument("--auto", action="store_true", help="Calibrate both schedules")
    parser.add_argument(
        "--out", type=Path, required=True, help="New JSON file for metrics only"
    )
    args = parser.parse_args()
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
    result = compare(data, args.seed, args.auto)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    show(result)


if __name__ == "__main__":
    main()
