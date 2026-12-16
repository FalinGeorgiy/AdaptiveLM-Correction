"""Exploratory paired test of delaying the first use of cached states."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

from bench import ROOT, read, save, setup, split
from model import Config, evaluate
from train import fit

ORDERS = {
    614: ["full", "early", "late"],
    624: ["full", "late", "early"],
    615: ["early", "late", "full"],
    625: ["late", "early", "full"],
    616: ["late", "full", "early"],
    626: ["early", "full", "late"],
}


def run(data, out):
    inputs = setup(data, out / "base")
    meta = read(out / "base" / "manifest.json")
    meta["orders"] = {str(k): v for k, v in ORDERS.items()}
    meta["warm_by_arm"] = {"full": 3, "early": 3, "late": 6}
    for path in ["followup.py", "followup.md"]:
        meta["sources"][path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    manifest = out / "manifest.json"
    if manifest.exists() and read(manifest) != meta:
        raise ValueError("Use a new folder for changed inputs")
    save(manifest, meta)
    folder = out / "runs"
    folder.mkdir(exist_ok=True)
    for method in ["full", "combined"]:
        fit(
            inputs["a"]["train"][:64],
            inputs["a"]["valid"][:32],
            method,
            530,
            Config(warm=1, epochs=3),
            schedule=None if method == "full" else [4, 1, 2],
        )
    for seed, arms in ORDERS.items():
        d = inputs[split(seed)]
        for arm in arms:
            path = folder / f"{seed}-{arm}.json"
            if path.exists():
                continue
            c = replace(Config(), warm=meta["warm_by_arm"][arm])
            m, stats = fit(
                d["train"], d["valid"], "full" if arm == "full" else "combined", seed, c
            )
            stats.update(
                split=split(seed), method=arm, warm=c.warm, test=evaluate(m, d["test"])
            )
            del m
            save(path, stats)
            print(
                seed,
                arm,
                round(stats["elapsed_s"], 3),
                round(min(e["valid"]["bpb"] for e in stats["epochs"]), 4),
                stats.get("first_partial_epoch"),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
