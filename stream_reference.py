"""Descriptive control using the earlier fixed eight-byte table on the same split."""

import argparse
import json
from pathlib import Path

import numpy as np

from stream_data import sha, stream
from suffix_init import estimate, indices


def reference(data):
    ids, tables, _, probs = estimate(data["train"], extended=True)
    preds = probs.argmax(1)
    scores = {}
    for k in ("valid", "test", "transfer"):
        rows = data[k]
        ix = indices(ids, tables, rows[:, :-1])
        y = rows[:, 1:]
        actual = np.log(probs[ix, y])
        normalizers = np.log((probs**0.8).sum(axis=1))
        loss = normalizers[ix] - 0.8 * actual
        scores[k] = dict(
            tokens=y.size,
            accuracy=float((preds[ix] == y).mean()),
            bpb=float(loss.mean() / np.log(2)),
        )
    return dict(
        data={k: sha(x.tobytes()) for k, x in data.items()},
        contexts=list(map(len, tables)),
        scale=0.8,
        scores=scores,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    print(json.dumps(reference(stream(args.data, args.download)[0]), indent=2))
