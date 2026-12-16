"""Reproducible timing and separate offline counterfactual gradient evaluation."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from corpus import prepare
from model import Config, evaluate
from samples import datasets, transfer_data
from train import fit, flat

ROOT = Path(__file__).parent.resolve()
ARMS = ("full", "adaptive", "combined", "unscaled", "short")
ORDERS = {
    611: ("full", "adaptive", "combined", "short", "unscaled"),
    621: ("unscaled", "short", "combined", "adaptive", "full"),
    612: ("adaptive", "combined", "unscaled", "full", "short"),
    622: ("short", "full", "unscaled", "combined", "adaptive"),
    613: ("combined", "unscaled", "full", "short", "adaptive"),
    623: ("adaptive", "short", "full", "unscaled", "combined"),
}


# The three main arms appear in each of their six relative orders once.
def split(seed):
    return "a" if seed < 620 else "b"


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, p)


def read(p):
    return json.loads(p.read_text())


def load_data(data, download=False):
    prepare(data, download)
    sets = dict(a=datasets(data), b=transfer_data(data))
    all_rows = [row for d in sets.values() for arr in d.values() for row in arr]
    if len(set(map(bytes, all_rows))) != len(all_rows):
        raise ValueError("Duplicate window")
    return sets


def setup(data, out, download=False):
    sets = load_data(data, download)
    files = [
        "corpus.py",
        "byte_data.py",
        "samples.py",
        "train.py",
        "model.py",
        "correction.py",
        "bench.py",
        "protocol.md",
    ]
    meta = dict(
        config=asdict(Config()),
        mix=0.8,
        shrink=4.0,
        orders={str(k): list(v) for k, v in ORDERS.items()},
        python=platform.python_version(),
        mlx=importlib.metadata.version("mlx"),
        numpy=np.__version__,
        hardware=mx.device_info()["device_name"],
        device=str(mx.default_device()),
        sources={k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest() for k in files},
        datasets={
            a: {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in d.items()}
            for a, d in sets.items()
        },
    )
    out.mkdir(exist_ok=True, parents=True)
    file = out / "manifest.json"
    if file.exists() and read(file) != meta:
        raise ValueError("Use a new folder for changed inputs")
    save(file, meta)
    for k in ("runs", "audit", "weights"):
        (out / k).mkdir(exist_ok=True)
    mx.set_cache_limit(256 * 1024**2)
    return sets


def run(data, out, download=False, stage="all"):
    sets = setup(data, out, download)
    c = Config()
    if stage != "audit":
        for name in ("full", "adaptive", "unscaled", "combined"):
            fit(
                sets["a"]["train"][:64],
                sets["a"]["valid"][:32],
                name,
                530,
                replace(c, warm=1, epochs=3),
                schedule=None if name == "full" else [4, 1, 2],
            )
        for seed, arms in ORDERS.items():
            ref = None
            d = sets[split(seed)]
            for name in arms:
                key = f"{seed}-{name}"
                p = out / "runs" / (key + ".json")
                if p.exists():
                    stats = read(p)
                else:
                    model, stats = fit(
                        d["train"],
                        d["valid"],
                        "full" if name == "short" else name,
                        seed,
                        replace(c, epochs=10 if name == "short" else 12),
                    )
                    stats.update(
                        split=split(seed), method=name, test=evaluate(model, d["test"])
                    )
                    if not all(stats.get("first_partial_changed", {}).values()):
                        raise ValueError("Missing update")
                    if seed in (611, 621):
                        mx.save_safetensors(
                            str(out / "weights" / (key + ".safetensors")), flat(model)
                        )
                    save(p, stats)
                    del model
                    print(
                        key,
                        round(stats["elapsed_s"], 3),
                        round(min(e["valid"]["bpb"] for e in stats["epochs"]), 4),
                        round(stats["test"]["bpb"], 4),
                        [int(e["fresh_fraction"] * 4) for e in stats["epochs"]],
                        flush=True,
                    )
                if ref is not None and stats["init"] != ref:
                    raise ValueError("Mismatched initialization")
                ref = stats["init"]
    if stage != "timing":
        for seed in ORDERS:
            p = out / "audit" / f"{seed}.json"
            if p.exists():
                continue
            ref = read(out / "runs" / f"{seed}-adaptive.json")
            d = sets[split(seed)]
            _, a = fit(d["train"], d["valid"], "adaptive", seed, c, audit=True)
            if ref["init"] != a["init"] or not a["audits"]:
                raise ValueError("Invalid audit run")
            a["max_valid_gap"] = max(
                abs(x["valid"]["bpb"] - y["valid"]["bpb"])
                for x, y in zip(a["epochs"], ref["epochs"], strict=True)
            )
            a["same_schedule"] = [i["fresh_fraction"] for i in a["epochs"]] == [
                i["fresh_fraction"] for i in ref["epochs"]
            ]
            save(p, a)
            print(
                "audit",
                seed,
                len(a["audits"]),
                a["max_valid_gap"],
                a["same_schedule"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--stage", choices=["timing", "audit", "all"], default="all")
    run(**vars(p.parse_args()))
