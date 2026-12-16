"""Train with full or subsampled batches and run the paired study in selection.md."""

import argparse
import hashlib
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from bench import ROOT, read, save, setup
from correction import vec
from model import LM, Config, evaluate, make_update, objective
from sampler import partition, sample_indices
from train import digest, flat, validate

CANDIDATES = {"uniform": 1, "balanced": 16}
ORDERS = {
    631: ("full", "uniform", "balanced"),
    641: ("full", "balanced", "uniform"),
    632: ("uniform", "balanced", "full"),
    642: ("balanced", "uniform", "full"),
    633: ("balanced", "full", "uniform"),
    643: ("uniform", "full", "balanced"),
}


def audit(m, rows, seed, step):
    """Enumerate omissions at one fixed state. Never update the optimizer."""

    def gradient(batch):
        b = mx.array(batch, mx.int32)
        _, g = nn.value_and_grad(m, lambda: objective(m, b, None, len(b)))()
        return vec(g)

    ref = gradient(rows)
    norm = mx.linalg.norm(ref)
    out = {}
    for mode, k in CANDIDATES.items():
        groups = partition(rows, np.random.default_rng([seed, step]), k)
        estimates = mx.stack([gradient(np.delete(rows, g, axis=0)) for g in groups])
        errors = mx.linalg.norm(estimates - ref, axis=1) / norm
        bias = mx.linalg.norm(estimates.mean(axis=0) - ref) / norm
        out[mode] = dict(errors=errors.tolist(), mean_gradient_error=bias.item())
    return out


def fit_sampled(
    train, valid, method, seed, c=Config(), *, diagnostic=False, verbose=False
):
    """All active rows run through every layer. The base batch order matches train.fit."""
    validate(train, c)
    if method not in ("full", *CANDIDATES):
        raise ValueError(method)
    if (
        valid.ndim != 2
        or valid.shape[1] != c.context + 1
        or valid.dtype != np.uint8
        or not len(valid)
    ):
        raise ValueError("Invalid validation data")
    if set(map(bytes, train)) & set(map(bytes, valid)):
        raise ValueError("Overlapping train/validation windows")
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = LM(c)
    opt = optim.AdamW(learning_rate=c.lr, weight_decay=0.01, bias_correction=True)
    opt.init(model.trainable_parameters())
    tile = c.batch // 4
    grouped = train[rng.permutation(len(train))].reshape(-1, tile, c.context + 1)
    steps = c.epochs * (len(train) // c.batch)
    mx.eval(model.parameters(), opt.state)
    initial = digest(flat(model))
    logs = []
    updates = {}
    order_hash = hashlib.sha256()
    step = 0
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    for epoch in range(1, c.epochs + 1):
        order = rng.permutation(len(grouped)).reshape(-1, 4)
        order_hash.update(order.astype("<i8").tobytes())
        losses = []
        targets = 0
        selection_time = 0.0
        for group in order:
            step += 1
            rows = grouped[group].reshape(c.batch, -1)
            if diagnostic and epoch == c.warm + 1:
                return model, dict(
                    seed=seed,
                    step=step,
                    init=initial,
                    warm=logs,
                    audit=audit(model, rows, seed, step),
                )
            if method != "full" and epoch > c.warm:
                mark = perf_counter()
                keep = sample_indices(
                    rows, np.random.default_rng([seed, step]), CANDIDATES[method]
                )
                rows = rows[keep]
                selection_time += perf_counter() - mark
            n = len(rows)
            targets += n * c.context
            if n not in updates:
                updates[n] = make_update(model, opt, n)
            lr = (
                c.lr
                * min(1.0, step / 8)
                * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / max(1, steps - 1)))
            )
            loss = updates[n](mx.array(rows, mx.int32), None, mx.array(lr, mx.float32))
            mx.eval(model.parameters(), opt.state, loss)
            losses.append(loss.item())
        valid_scores = evaluate(model, valid)
        if not math.isfinite(valid_scores["bpb"]) or not math.isfinite(sum(losses)):
            raise FloatingPointError("Non-finite training loss")
        log = dict(
            epoch=epoch,
            elapsed_s=perf_counter() - start,
            train_nll=float(np.mean(losses)),
            valid=valid_scores,
            targets=targets,
            selection_s=selection_time,
        )
        logs.append(log)
        if verbose:
            print(
                method,
                epoch,
                round(log["elapsed_s"], 3),
                round(valid_scores["bpb"], 4),
                targets,
                flush=True,
            )
    mx.synchronize()
    elapsed = perf_counter() - start
    peak = mx.get_peak_memory()
    return model, dict(
        seed=seed,
        method=method,
        init=initial,
        final=digest(flat(model)),
        steps=step,
        order=order_hash.hexdigest(),
        epochs=logs,
        elapsed_s=elapsed,
        peak_mlx_bytes=peak,
    )


def run(data, out):
    inputs = setup(data, out / "base")
    meta = read(out / "base" / "manifest.json")
    for k in ("mix", "shrink"):
        del meta[k]
    meta.update(
        orders={str(s): list(v) for s, v in ORDERS.items()},
        candidates=CANDIDATES,
        splits={str(s): "a" if s < 640 else "b" for s in ORDERS},
    )
    for name in ("sampler.py", "sampling_bench.py", "selection.md"):
        meta["sources"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    path = out / "manifest.json"
    if path.exists() and read(path) != meta:
        raise ValueError("Use a new folder for changed inputs")
    save(path, meta)
    for folder in ("runs", "audit"):
        (out / folder).mkdir(exist_ok=True)
    c = Config()
    # Exercise both batch shapes before collecting timings.
    fit_sampled(
        inputs["a"]["train"][:64],
        inputs["a"]["valid"][:32],
        "balanced",
        630,
        replace(c, warm=1, epochs=3),
    )
    for diagnostic in (False, True):
        for seed, arms in ORDERS.items():
            split = meta["splits"][str(seed)]
            d = inputs[split]
            for arm in ("full",) if diagnostic else arms:
                p = (
                    out / "audit" / f"{seed}.json"
                    if diagnostic
                    else out / "runs" / f"{seed}-{arm}.json"
                )
                if p.exists():
                    continue
                m, stats = fit_sampled(
                    d["train"], d["valid"], arm, seed, c, diagnostic=diagnostic
                )
                stats["split"] = split
                if not diagnostic:
                    stats["test"] = evaluate(m, d["test"])
                save(p, stats)
                del m
                print(p.stem, round(stats.get("elapsed_s", 0), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
