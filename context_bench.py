"""Time both three-byte recipes against the original full and count methods."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from context_design import ORDERS, split
from context_init import indexes, transitions
from count_bench import CONFIGS, run_suite
from count_train import CONTEXT, DIRECT


def controls(data):
    table = transitions(data["train"])
    probs = table[-1]
    result = {}
    for part in ("valid", "test"):
        rows = data[part]
        target = rows[:, 1:]
        idx = indexes(table, rows[:, :-1])
        result[part] = dict(
            bpb=float(-np.log2(probs[idx, target]).mean()),
            accuracy=float((probs.argmax(axis=1)[idx] == target).mean()),
            tokens=target.size,
        )
    return result


def run(data, out, require_cuda=False):
    if require_cuda and (not mx.cuda.is_available() or mx.default_device() != mx.gpu):
        raise RuntimeError("The benchmark requires MLX on CUDA")
    names = [
        "context_init.py",
        "context_bench.py",
        "context_design.py",
        "context_protocol.md",
    ]
    run_suite(
        data,
        out,
        ORDERS,
        {**CONFIGS, "context": CONTEXT, "direct": DIRECT},
        split,
        controls,
        names,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-cuda", action="store_true")
    run(**vars(parser.parse_args()))
