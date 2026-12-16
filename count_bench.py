"""Paired timing, train-only statistical controls and checkpoint verification."""

import argparse
import hashlib
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench import ROOT, read, save, setup
from count_init import CODES, initialize, transitions
from count_train import COUNT, train_model
from model import LM, Config, evaluate
from train import digest, flat

CONFIGS = {"full": Config(), "count": COUNT}
SEEDS = (671, 681, 672, 682, 673, 683, 674, 684)


def split(seed):
    return "a" if seed < 680 else "b"


def order(seed):
    first = (seed % 10 in (1, 4)) == (split(seed) == "a")
    return ["full", "count"] if first else ["count", "full"]


def table_scores(table, rows):
    ids, left, right, probs = table
    lookup = np.broadcast_to(np.arange(CODES), (CODES, CODES)).copy()
    lookup[left, right] = np.arange(CODES, len(probs))
    tokens = ids[rows[:, :-1]]
    idx = tokens.copy()
    idx[:, 1:] = lookup[tokens[:, :-1], tokens[:, 1:]]
    target = rows[:, 1:]
    return dict(
        bpb=float(-np.log2(probs[idx, target]).mean()),
        accuracy=float((probs.argmax(axis=1)[idx] == target).mean()),
        tokens=target.size,
    )


def controls(d):
    table = transitions(d["train"])
    mx.random.seed(670)
    model = LM(COUNT)
    initialize(model, d["train"])
    return {
        key: dict(table=table_scores(table, d[key]), initial=evaluate(model, d[key]))
        for key in ("valid", "test")
    }


def check_checkpoint(path, c, d, stats):
    weights = mx.load(str(path))
    if digest(weights) != stats["final"]:
        raise ValueError("Weight fingerprint mismatch")
    m = LM(c)
    m.load_weights(list(weights.items()))
    m.eval()
    check = evaluate(m, d["test"])
    gap = abs(stats["test"]["bpb"] - check["bpb"])
    if gap > 1e-5 or stats["test"]["accuracy"] != check["accuracy"]:
        raise ValueError("Restored model differs")
    return gap


def run(data, out, repeat=False):
    # The repeat reverses treatment order for the last paired seed per split.
    seeds = (674, 684) if repeat else SEEDS
    orders = {str(s): order(s)[::-1] if repeat else order(s) for s in seeds}
    run_suite(data, out, orders, CONFIGS, split, controls, ["count_protocol.md"])


def run_suite(
    data,
    out,
    orders,
    configs,
    split_for,
    make_controls,
    sources,
    fit=train_model,
    extra=None,
):
    """Time complete recipes with common data, warm-up, logging and reload checks."""
    inputs = setup(data, out / "base")
    meta = read(out / "base" / "manifest.json")
    if extra is not None:
        for key, d in extra(inputs).items():
            if key in inputs:
                raise ValueError("Duplicate split")
            inputs[key] = d
            meta["datasets"][key] = {
                part: hashlib.sha256(rows.tobytes()).hexdigest()
                for part, rows in d.items()
            }
    for k in ("config", "mix", "shrink"):
        del meta[k]
    meta.update(
        orders=orders,
        configs={k: asdict(c) for k, c in configs.items()},
    )
    for name in (
        "count_init.py",
        "count_train.py",
        "count_bench.py",
        *sources,
    ):
        meta["sources"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    manifest = out / "manifest.json"
    if manifest.exists() and read(manifest) != meta:
        raise ValueError("Use a new folder for changed inputs")
    save(manifest, meta)
    for folder in ("runs", "weights"):
        (out / folder).mkdir(exist_ok=True)
    d = inputs["a"]
    for k, c in configs.items():
        warm = replace(c, epochs=2, warm=1) if c.epochs > 1 else c
        fit(d["train"][:64], d["valid"][:32], k, 670, warm)
    for key_seed, modes in orders.items():
        seed = int(key_seed)
        d = inputs[split_for(seed)]
        for mode in modes:
            key = f"{seed}-{mode}"
            record = out / "runs" / f"{key}.json"
            path = out / "weights" / f"{key}.safetensors"
            if record.exists() and path.exists():
                continue
            model, stats = fit(d["train"], d["valid"], mode, seed, configs[mode])
            stats.update(split=split_for(seed), test=evaluate(model, d["test"]))
            mx.save_safetensors(str(path), flat(model))
            del model
            stats["reload_gap"] = check_checkpoint(path, configs[mode], d, stats)
            save(record, stats)
            print(
                key,
                round(stats["elapsed_s"], 3),
                round(stats["epochs"][-1]["valid"]["bpb"], 4),
                round(stats["test"]["bpb"], 4),
                round(stats["test"]["accuracy"], 4),
                flush=True,
            )
    save(out / "controls.json", {key: make_controls(d) for key, d in inputs.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--repeat",
        action="store_true",
        help="Repeat seeds 674 and 684 in reverse treatment order in a separate directory",
    )
    run(**vars(p.parse_args()))
