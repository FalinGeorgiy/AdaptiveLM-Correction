"""Measure learning-rate calibration and progressive growth on three source splits."""

import argparse
from pathlib import Path

import mlx.core as mx

from context_bench import controls as table_scores
from count_bench import run_suite
from count_train import CONTEXT, WIDE, train_model
from generalization import independent
from growth_design import ARMS, ORDERS, split
from growth_train import fit
from model import evaluate


def controls(data):
    small, stats = train_model(data["train"], data["valid"], "context", 790, CONTEXT)
    return dict(
        table=table_scores(data),
        compact=dict(
            seed=790,
            valid=stats["epochs"][0]["valid"],
            test=evaluate(small, data["test"]),
        ),
    )


def run(data, out, download=False, require_cuda=False):
    if require_cuda and (not mx.cuda.is_available() or mx.default_device() != mx.gpu):
        raise RuntimeError("The benchmark requires MLX on CUDA")
    names = [
        "context_init.py",
        "wide_init.py",
        "context_bench.py",
        "context_design.py",
        "grow.py",
        "growth_train.py",
        "growth_design.py",
        "generalization.py",
        "growth_bench.py",
        "growth_protocol.md",
    ]

    def extra(inputs):
        return {"c": independent(data, inputs, download)}

    run_suite(
        data,
        out,
        ORDERS,
        {k: WIDE for k in ARMS},
        split,
        controls,
        names,
        fit=fit,
        extra=extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch the two additional archives for C",
    )
    run(**vars(p.parse_args()))
