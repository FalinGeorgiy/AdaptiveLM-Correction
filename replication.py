"""Fresh seed blocks on the existing C rows. See replication.md for the estimand."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx

from bench import ROOT, read, save, setup
from count_train import CONTEXT, WIDE, train_model
from generalization import independent
from growth_train import fit
from model import evaluate

SEEDS = (
    4072710,
    19599,
    4386274,
    3698279,
    5643743,
    3723693,
    3926709,
    1221173,
    3999016,
    6020567,
)
FIRST = {6, 7, 2, 9, 1}
PAIR = ["grow", "wide-auto"]
ORDERS = {
    str(seed): (PAIR if i in FIRST else PAIR[::-1]) + ["context"]
    for i, seed in enumerate(SEEDS)
}
CONFIGS = {"grow": WIDE, "wide-auto": WIDE, "context": CONTEXT}


def measure(data, mode, seed):
    runner = train_model if mode == "context" else fit
    return runner(data["train"], data["valid"], mode, seed, CONFIGS[mode])


def run(data, out, download=False, require_cuda=False):
    if require_cuda and (not mx.cuda.is_available() or mx.default_device() != mx.gpu):
        raise RuntimeError("CUDA required")
    out.mkdir(parents=True, exist_ok=False)
    inputs = setup(data, out / "base", download)
    d = independent(data, inputs, download)
    meta = read(out / "base/manifest.json")
    for key in ("config", "mix", "shrink"):
        del meta[key]
    meta.update(orders=ORDERS, configs={k: asdict(c) for k, c in CONFIGS.items()})
    meta["datasets"]["c"] = {
        key: hashlib.sha256(arr.tobytes()).hexdigest() for key, arr in d.items()
    }
    for name in (
        "replication.py",
        "replication.md",
        "growth_train.py",
        "growth_design.py",
        "grow.py",
        "count_train.py",
        "count_init.py",
        "wide_init.py",
        "context_init.py",
        "generalization.py",
    ):
        meta["sources"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    save(out / "manifest.json", meta)
    (out / "runs").mkdir()
    for mode in CONFIGS:
        measure(inputs["a"], mode, 670)
    for seed in SEEDS:
        orders = set()
        for mode in ORDERS[str(seed)]:
            model, stats = measure(d, mode, seed)
            stats.update(split="c", test=evaluate(model, d["test"]))
            del model
            orders.add(stats["epochs"][0]["order"])
            save(out / "runs" / f"{seed}-{mode}.json", stats)
            print(seed, mode, round(stats["elapsed_s"], 3), flush=True)
        if len(orders) != 1:
            raise ValueError("Mismatched batch order")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    run(**vars(p.parse_args()))
