"""Validation sensitivity of the training-only statistical component on nested subsets."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from context_init import CODES, factor, indexes, transitions
from corpus import prepare
from generalization import independent
from samples import datasets, transfer_data


def evaluate(rows, valid):
    table = transitions(rows)
    ids, pairs, triples, prob = table
    x = ids[rows[:, :-1]]
    keys = CODES * x[:, :-1] + x[:, 1:]
    deep = CODES**2 * x[:, :-2] + keys[:, 1:]
    hid, decoder = factor(prob)
    logits = hid @ decoder.T
    logits -= logits.max(1, keepdims=True)
    approx = np.exp(logits)
    approx /= approx.sum(1, keepdims=True)
    idx = indexes(table, valid[:, :-1])
    target = valid[:, 1:]
    loss = -np.log2(prob[idx, target]).mean()
    return dict(
        digest=hashlib.sha256(rows.tobytes()).hexdigest(),
        valid_bpb=round(float(loss), 9),
        valid_accuracy=float((prob.argmax(1)[idx] == target).mean()),
        rank87_bpb=round(float(-np.log2(approx[idx, target]).mean()), 9),
        unused_pairs=int((~np.isin(pairs, keys)).sum()),
        unused_triples=int((~np.isin(triples, deep)).sum()),
    )


def main(data, download=False):
    prepare(data, download)
    sets = dict(a=datasets(data), b=transfer_data(data))
    sets["c"] = independent(data, sets, download)
    ref = json.loads(
        (Path(__file__).parent / "contexts/growth/manifest.json").read_bytes()
    )
    writer = None
    for part, d in sets.items():
        for name, arr in d.items():
            if hashlib.sha256(arr.tobytes()).hexdigest() != ref["datasets"][part][name]:
                raise ValueError("Unexpected rows")
        for size in (32, 64, 128, 256):
            for seed in range(900, 910) if size < 256 else [None]:
                train = d["train"]
                if seed is not None:
                    rng = np.random.default_rng(seed)
                    train = np.vstack(
                        [
                            v[rng.permutation(len(v))[: size // 2]]
                            for v in np.split(train, 2)
                        ]
                    )
                record = dict(
                    split=part,
                    windows=size,
                    seed=seed,
                    python=platform.python_version(),
                    numpy=np.__version__,
                    **evaluate(train, d["valid"]),
                )
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=record, lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    main(**vars(p.parse_args()))
