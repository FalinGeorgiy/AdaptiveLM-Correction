"""Measure whether a short depth probe predicts longer continuation outcomes."""

import argparse
from pathlib import Path

import numpy as np
import torch

import small_plan as p
from small_controller import Branches
from small_data import EXPECTED, inputs
from small_train import emit, fingerprint, sync


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 required")
    arrays = inputs(args.data, args.download)
    batches = torch.tensor(arrays["train"], device="cuda", dtype=torch.long).view(
        p.STEPS, p.BATCH, 129
    )
    signal = torch.tensor(arrays["signal"], device="cuda", dtype=torch.long)
    start = sync()
    forks = Branches(batches, signal)
    emit(
        "origin",
        initial=fingerprint(forks.net),
        gpu=torch.cuda.get_device_name(),
        seed=p.SEED,
        hashes=EXPECTED,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
    )
    for i, (step, depth) in enumerate(((2048, 4), (3072, 6), (4096, 8))):
        forks.advance(depth, step - forks.cursor)
        digest = fingerprint(forks.net)
        result = forks.fork(offline=True, reverse=bool(i % 2))
        if (
            digest != fingerprint(forks.net)
            or forks.cursor != step
            or forks.depth != depth
        ):
            raise ValueError("Rollback failed")
        emit("fork", origin=digest, **result)
    emit("done", seconds=sync() - start)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    main()
