"""Fresh full-depth matched pairs, ordered before observing outcomes."""

import hashlib
from pathlib import Path

import numpy as np
import torch

import small_plan as p
from small_data import EXPECTED, inputs
from small_train import emit, fit, model, optimizer, score, sync, update

SEEDS = (782903, 468701, 953021)


def pair(seed):
    p.SEED = seed
    order = p.BACKENDS if SEEDS.index(seed) == 1 else p.BACKENDS[::-1]
    torch.set_num_threads(2)
    emit(
        "config",
        seed=seed,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        steps=p.STEPS,
        batch=p.BATCH,
        width=p.WIDTH,
        depth=p.DEPTH,
    )
    start = sync()
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(p.STEPS, p.BATCH, 129)[
        np.random.default_rng(seed).permutation(p.STEPS)
    ]
    digest = hashlib.sha256(arr).hexdigest()
    batches = torch.tensor(arr, device="cuda", dtype=torch.long)
    signal = torch.tensor(data["signal"], device="cuda", dtype=torch.long)
    dummy = model().cuda()
    opt = optimizer(dummy)
    for i, depth in enumerate((p.SHORT, p.DEPTH) * 2, 1):
        update(dummy, opt, batches[i - 1], depth, i)
        score(dummy, signal, depth)
    del dummy, opt
    emit("data", hashes=EXPECTED, order=digest, setup=sync() - start)
    with torch.cuda.stream(torch.cuda.Stream()):
        hashes = [fit(arm, batches, signal, Path(".")) for arm in order]
    if len(set(hashes)) != 1:
        raise ValueError("Mismatched initializations")
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    import sys

    pair(int(sys.argv[1]))
