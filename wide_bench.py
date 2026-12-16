"""Exploratory scaling test with 16 blocks of width 768 and full gradients."""

import argparse
from pathlib import Path

import mlx.core as mx

from context_bench import controls
from count_bench import run_suite
from count_train import WIDE
from model import Config

FULL = Config(width=WIDE.width, layers=WIDE.layers, split=WIDE.split, lr=0.0003)
ORDERS = {"731": ["full", "wide"], "741": ["wide", "full"]}


def split(seed):
    return {731: "a", 741: "b"}[seed]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-cuda", action="store_true")
    args = p.parse_args()
    if args.require_cuda and (
        not mx.cuda.is_available() or mx.default_device() != mx.gpu
    ):
        raise RuntimeError("The benchmark requires MLX on CUDA")
    run_suite(
        args.data,
        args.out,
        ORDERS,
        {"full": FULL, "wide": WIDE},
        split,
        controls,
        [
            "context_init.py",
            "context_design.py",
            "context_bench.py",
            "wide_init.py",
            "wide_bench.py",
            "wide_protocol.md",
        ],
    )
