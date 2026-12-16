"""Full-batch training loop shared by the default and count-initialized models."""

import hashlib
import math
from dataclasses import dataclass
from time import perf_counter as clock

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

import context_init
from count_init import initialize
from model import LM, Config, evaluate, make_update
from train import digest, flat, validate

COUNT = Config(epochs=4, lr=0.00075)


@dataclass(frozen=True)
class ContextConfig:
    """The dense recipes have no cache schedule or cache warm-up epochs."""

    width: int = Config.width
    layers: int = Config.layers
    split: int = Config.split
    context: int = Config.context
    batch: int = Config.batch
    epochs: int = 1
    lr: float = 2e-6


CONTEXT = ContextConfig()
DIRECT = ContextConfig(epochs=0, lr=0.0)
WIDE = ContextConfig(width=768, layers=16, split=10)
RECIPES = {"context": CONTEXT, "direct": DIRECT, "wide": WIDE}


def train_model(train, valid, mode, seed, c, verbose=False):
    if mode in RECIPES:
        if c != RECIPES[mode]:
            raise ValueError("Unexpected context recipe")
    elif mode not in ("full", "count") or not isinstance(c, Config):
        raise ValueError(mode)
    if mode == "wide":
        from wide_init import initialize as initializer
    elif mode in RECIPES:
        initializer = context_init.initialize
    else:
        initializer = initialize if mode == "count" else None
    return fit_dense(
        train, valid, mode, seed, c, initializer, adamw, mode not in RECIPES, verbose
    )


def adamw(lr):
    return optim.AdamW(learning_rate=lr, weight_decay=0.01, bias_correction=True)


def fit_dense(
    train,
    valid,
    mode,
    seed,
    c,
    initializer,
    optimizer,
    warmup,
    verbose=False,
    audit_start=False,
):
    """Fit paired recipes with an explicit initializer, optimizer and schedule."""
    validate(train, c)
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
    if initializer is not None:
        mark = clock()
        initializer(model, train)
        mx.eval(model.parameters())
        build_s = clock() - mark
    if audit_start:
        fitted = digest(flat(model))
    steps = c.epochs * len(train) // c.batch
    if steps:
        opt = optimizer(c.lr)
        opt.init(model.trainable_parameters())
        mx.eval(opt.state)
        tile = c.batch // 4
        grouped = train[rng.permutation(len(train))].reshape(-1, tile, c.context + 1)
        order_hash = hashlib.sha256()
        update = make_update(model, opt, c.batch)
    logs = []
    step = 0
    if not steps:
        scores = evaluate(model, valid)
        if not math.isfinite(scores["bpb"]):
            raise FloatingPointError("Non-finite loss")
        logs.append(dict(epoch=0, elapsed_s=clock() - start, valid=scores))
        if verbose:
            print(mode, 0, round(logs[0]["elapsed_s"], 3), round(scores["bpb"], 4))
    for epoch in range(1, c.epochs + 1):
        losses = []
        for group in rng.permutation(len(grouped)).reshape(-1, 4):
            step += 1
            rows = grouped[group].reshape(c.batch, -1)
            order_hash.update(rows.tobytes())
            lr = (
                c.lr
                * (min(1.0, step / 8) if warmup else 1.0)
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
        **({"start": fitted} if audit_start else {}),
        final=digest(weights),
        parameters=sum(v.size for v in weights.values()),
        steps=steps,
        elapsed_s=elapsed,
        build_s=build_s,
        peak_mlx_bytes=mx.get_peak_memory(),
        epochs=logs,
    )
