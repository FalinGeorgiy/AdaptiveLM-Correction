"""Full-batch training loop shared by the default and count-initialized models."""

import hashlib
import math
from time import perf_counter as clock

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from count_init import initialize
from model import LM, Config, evaluate, make_update
from train import digest, flat, validate

COUNT = Config(epochs=4, lr=0.00075)


def train_model(train, valid, mode, seed, c, verbose=False):
    validate(train, c)
    if mode not in ("full", "count"):
        raise ValueError(mode)
    if (
        not len(valid)
        or valid.ndim != 2
        or valid.shape[1] != c.context + 1
        or valid.dtype != np.uint8
    ):
        raise ValueError("Invalid validation data")
    if set(map(bytes, train)) & set(map(bytes, valid)):
        raise ValueError("Overlapping train/validation windows")
    mx.synchronize()
    mx.reset_peak_memory()
    start = clock()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = LM(c)
    mx.eval(model.parameters())
    initial = digest(flat(model))
    build_s = 0.0
    if mode == "count":
        mark = clock()
        initialize(model, train)
        mx.eval(model.parameters())
        build_s = clock() - mark
    opt = optim.AdamW(learning_rate=c.lr, weight_decay=0.01, bias_correction=True)
    opt.init(model.trainable_parameters())
    mx.eval(opt.state)
    tile = c.batch // 4
    grouped = train[rng.permutation(len(train))].reshape(-1, tile, c.context + 1)
    steps = c.epochs * len(train) // c.batch
    order_hash = hashlib.sha256()
    update = make_update(model, opt, c.batch)
    logs = []
    step = 0
    for epoch in range(1, c.epochs + 1):
        losses = []
        for group in rng.permutation(len(grouped)).reshape(-1, 4):
            step += 1
            rows = grouped[group].reshape(c.batch, -1)
            order_hash.update(rows.tobytes())
            lr = (
                c.lr
                * min(1.0, step / 8)
                * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / max(1, steps - 1)))
            )
            loss = update(mx.array(rows, mx.int32), None, mx.array(lr, mx.float32))
            mx.eval(model.parameters(), opt.state, loss)
            losses.append(loss.item())
        scores = evaluate(model, valid)
        if not math.isfinite(scores["bpb"]) or not math.isfinite(sum(losses)):
            raise FloatingPointError("Non-finite loss")
        log = dict(
            epoch=epoch,
            elapsed_s=clock() - start,
            train_nll=float(np.mean(losses)),
            valid=scores,
            order=order_hash.hexdigest(),
        )
        logs.append(log)
        if verbose:
            print(
                mode,
                epoch,
                round(log["elapsed_s"], 3),
                round(scores["bpb"], 4),
                flush=True,
            )
    mx.synchronize()
    elapsed = clock() - start
    weights = flat(model)
    return model, dict(
        seed=seed,
        method=mode,
        base_init=initial,
        final=digest(weights),
        parameters=sum(v.size for v in weights.values()),
        steps=steps,
        elapsed_s=elapsed,
        build_s=build_s,
        peak_mlx_bytes=mx.get_peak_memory(),
        epochs=logs,
    )
