"""Reconstruct the published corpus hashes and ordered batches without training."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from bench import ROOT, load_data
from extended_data import split_e, split_f
from horizon_data import split_d

STUDIES = {
    "screen": ("a83aad0cf3336fb4b6c51439bd837c7a617684ea", "d"),
    "confirm": ("a83aad0cf3336fb4b6c51439bd837c7a617684ea", "d"),
    "extended": ("e4019dfaf7ea1eae9b244ac48f927516a3f3acd7", "e"),
    "recipes": ("5aa52dd8c5803c410907fe8bf54351a84e677924", "f"),
    "checkpoint": ("797065d2c83fa308f39e4a53d86764963f7acdf7", "d"),
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def order_hash(train, seed, cli=False):
    if cli:
        train = train[np.random.default_rng(seed).permutation(len(train))]
    rng = np.random.default_rng(seed)
    stream = hashlib.sha256()
    for _ in range(3):
        stream.update(train[rng.permutation(len(train))].tobytes())
    return stream.hexdigest()


def verify(data, studies, download=False, history=False):
    previous = load_data(data, download)
    sets = {}
    held_out = set()
    for phase in studies:
        revision, split = STUDIES[phase]
        path = ROOT / "contexts/horizon" / phase
        meta = json.loads((path / "manifest.json").read_bytes())
        if history:
            for name, expected in meta["sources"].items():
                actual = subprocess.check_output(
                    ["git", "show", revision + ":" + name], cwd=ROOT
                )
                if digest(actual) != expected:
                    raise ValueError(f"{phase} source mismatch in {name}")
        if split not in sets:
            parts = {"d": split_d, "e": split_e, "f": split_f}[split](
                data, previous, download
            )
            rows = set(map(bytes, np.vstack(list(parts.values()))))
            if len(rows) != sum(map(len, parts.values())) or rows & held_out:
                raise ValueError(f"Duplicate or reused test window on {split}")
            held_out.update(map(bytes, parts["test"]))
            sets[split] = parts
        parts = sets[split]
        cli = phase == "checkpoint"
        hashes = {
            k: digest(x.tobytes()) for k, x in parts.items() if not cli or k != "test"
        }
        expected = meta["datasets"] if cli else meta["datasets"][split]
        if hashes != expected:
            raise ValueError(f"Different {phase} data")
        orders = {str(meta["seed"]): meta["order"]} if cli else meta["orders"]
        count = 0
        for key, arms in orders.items():
            ordered = order_hash(parts["train"], int(key), cli)
            for arm in arms:
                name = arm if cli else key + "-" + arm
                record = json.loads((path / "runs" / (name + ".json")).read_bytes())
                r = record["stats"] if cli else record
                if r["order"] != ordered or r["method"] != arm or r["seed"] != int(key):
                    raise ValueError(f"Different stream in {name}")
                count += 1
        print(f"Verified {phase} ({count} runs)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--history",
        action="store_true",
        help="Verify measured source hashes using a full Git clone",
    )
    p.add_argument("--phase", choices=list(STUDIES), action="append")
    args = p.parse_args()
    verify(args.data, args.phase or STUDIES, args.download, args.history)
