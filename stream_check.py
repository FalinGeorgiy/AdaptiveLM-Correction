"""Reconstruct the archived sample and verify each input stream without a GPU."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from stream_data import sha, stream
from stream_plan import ORDERS

REVISION = "71889840459a30a97330f64f1cfb6c65250bc0cd"


def verify(root, data, download=False, history=False):
    meta = json.loads((root / "manifest.json").read_bytes())
    arrays, files = stream(data, download)
    if (
        files != meta["files"]
        or {k: sha(a.tobytes()) for k, a in arrays.items()} != meta["data"]
    ):
        raise ValueError("File or byte selection mismatch")
    if len(set(map(bytes, np.vstack(list(arrays.values()))))) != sum(
        map(len, arrays.values())
    ):
        raise ValueError("Duplicate window")
    if history:
        for name, value in meta["sources"].items():
            if (
                sha(
                    subprocess.check_output(
                        ["git", "show", REVISION + ":" + name],
                        cwd=Path(__file__).parent,
                    )
                )
                != value
            ):
                raise ValueError(f"Different source {name}")
    for seed, arms in ORDERS.items():
        train = arrays["train"]
        ids = np.random.default_rng(int(seed)).permutation(len(train))
        expected = sha(train[ids].tobytes())
        for arm in arms:
            r = json.loads((root / "runs" / f"{seed}-{arm}.json").read_bytes())
            if r["order"] != expected:
                raise ValueError("Unmatched input stream")
    print("Verified 18,944 unique windows and all eight training input hashes")


def verify_larger(root, data, download=False, history=False):
    from depth_data import larger
    from depth_report import control, load

    meta, full, grow = load(root)
    arrays, files = larger(data, download)
    if (
        meta["files"] != files
        or {k: sha(v.tobytes()) for k, v in arrays.items()} != meta["data"]
    ):
        raise ValueError("Different confirmation rows")
    if len(set(map(bytes, np.vstack(list(arrays.values()))))) != 34304:
        raise ValueError("Duplicate rows")
    train = arrays["train"]
    ids = np.random.default_rng(meta["seed"]).permutation(len(train))
    expected = sha(train[ids].tobytes())
    if not full["order"] == grow["order"] == expected:
        raise ValueError("Unmatched order")
    if history:
        rev = "e11984a83223c2246545bd6a112d0ba251ed5888"
        for name, value in meta["sources"].items():
            if (
                sha(
                    subprocess.check_output(
                        ["git", "show", rev + ":" + name], cwd=Path(__file__).parent
                    )
                )
                != value
            ):
                raise ValueError(f"Different source {name}")
    if (root / "four").exists():
        control(root, meta, grow)
        other = json.loads((root / "four/manifest.json").read_bytes())
        if history:
            for name, value in other["sources"].items():
                rev = "1e35ee169d4302116bdcc4748fc43b213c1a4213"
                if (
                    sha(
                        subprocess.check_output(
                            ["git", "show", rev + ":" + name], cwd=Path(__file__).parent
                        )
                    )
                    != value
                ):
                    raise ValueError(f"Different control source {name}")
        print("Verified the supplemental four-block control")
    print("Verified 34,304 additional windows and the 4,096-step pair")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--history", action="store_true")
    p.add_argument("--larger", action="store_true")
    args = p.parse_args()
    (verify_larger if args.larger else verify)(
        args.root, args.data, args.download, args.history
    )
