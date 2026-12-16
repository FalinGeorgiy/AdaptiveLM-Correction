"""Compare AdamW and Muon at matched training budgets and initial weights."""

import argparse
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim

import wide_init
from context_bench import controls
from count_bench import run_suite
from count_train import WIDE, adamw, fit_dense
from optimizer_design import ARMS, MUON_MULTIPLIER, ORDERS, PEAK, split


def hidden(path, weight):
    return ".layers." in path and weight.ndim == 2


class Hybrid(optim.MultiOptimizer):
    """The training loop supplies AdamW's rate. Preserve the matrix multiplier."""

    def __init__(self, lr):
        muon = optim.Muon(
            learning_rate=lr * MUON_MULTIPLIER,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=0.0,
        )
        super().__init__([muon, adamw(lr)], [hidden])

    @property
    def learning_rate(self):
        return self.optimizers[1].learning_rate

    @learning_rate.setter
    def learning_rate(self, lr):
        self.optimizers[0].learning_rate = lr * MUON_MULTIPLIER
        self.optimizers[1].learning_rate = lr


def fit(train, valid, mode, seed, c):
    if mode not in ARMS:
        raise ValueError(mode)
    init, optimizer = mode.split("-")
    return fit_dense(
        train,
        valid,
        mode,
        seed,
        c,
        wide_init.initialize if init == "adaptive" else None,
        Hybrid if optimizer == "muon" else adamw,
        warmup=False,
        audit_start=True,
    )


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
    names = [
        "context_init.py",
        "context_design.py",
        "context_bench.py",
        "wide_init.py",
        "optimizer_design.py",
        "optimizer_bench.py",
        "optimizer_protocol.md",
    ]
    run_suite(
        args.data,
        args.out,
        ORDERS,
        {m: replace(WIDE, lr=PEAK) for m in ARMS},
        split,
        controls,
        names,
        fit=fit,
    )
