"""Compare eight wide steps with a function-preserving switch to a wider LM."""

import hashlib
import math
from dataclasses import replace
from time import perf_counter as clock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map

import context_init
import wide_init
from count_train import CONTEXT, WIDE, adamw
from grow import blocks, expand
from growth_design import ARMS, MAX_RATE, MIN_RATE, PROBE_RATE, TARGET_KL
from model import LM, evaluate, make_update
from train import digest, flat, validate


def estimate_rate(divergence):
    """Use a local quadratic approximation of KL as a function of step size."""
    if not math.isfinite(divergence):
        raise FloatingPointError("Non-finite probe divergence")
    estimate = PROBE_RATE * math.sqrt(TARGET_KL / max(divergence, 1e-12))
    return max(MIN_RATE, min(MAX_RATE, estimate))


def calibrated_step(model, update, rows, probe, decay):
    """Estimate a peak rate and reuse AdamW's first gradient and moments."""
    base = tree_map(lambda w: w, model.parameters())
    initial = nn.log_softmax(model(probe), axis=-1)
    mx.eval(initial)
    loss = update(rows, None, mx.array(PROBE_RATE, mx.float32))
    proposed = nn.log_softmax(model(probe), axis=-1)
    kl = ((initial - proposed) * mx.exp(initial)).sum(-1).mean().item()
    peak = estimate_rate(kl)
    # AdamW's first parameter displacement is linear in its learning rate.
    # Its first and second moments do not depend on that rate.
    ratio = peak * decay / PROBE_RATE
    model.update(tree_map(lambda a, b: a + (b - a) * ratio, base, model.parameters()))
    return loss, dict(peak=peak, probe_kl=kl)


def switch(small, large, probe):
    before = small(probe)
    expand(small, large)
    gap = mx.abs(large(probe) - before).max().item()
    if not math.isfinite(gap) or gap > 0.005:
        raise ValueError(f"Expansion changed the predictor by {gap} logits")
    return gap


def fit(train, valid, mode, seed, c=WIDE, verbose=False):
    validate(train, c)
    if (
        mode not in ARMS
        or c.epochs != 1
        or c.width % CONTEXT.width
        or c.width <= CONTEXT.width
        or c.layers <= CONTEXT.layers
    ):
        raise ValueError("Expected a larger one-epoch Transformer")
    if len(train) < 2 * c.batch:
        raise ValueError("Growth requires at least two training batches")
    if (
        valid.ndim != 2
        or valid.shape[1] != c.context + 1
        or not len(valid)
        or valid.dtype != np.uint8
    ):
        raise ValueError("Invalid validation rows")
    if set(map(bytes, train)) & set(map(bytes, valid)):
        raise ValueError("Overlapping train/validation windows")
    growing = mode.startswith("grow")
    calibrate = mode.endswith("-auto")
    mx.synchronize()
    mx.reset_peak_memory()
    start = clock()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    large = LM(c)
    mx.eval(large.parameters())
    random_hash = digest(flat(large))
    mark = clock()
    if growing:
        m = LM(replace(CONTEXT, batch=c.batch))
        context_init.initialize(m, train)
    else:
        m = large
        wide_init.initialize(m, train)
    mx.eval(m.parameters())
    build_s = clock() - mark
    grouped = train[rng.permutation(len(train))].reshape(
        -1, c.batch // 4, c.context + 1
    )
    order = rng.permutation(len(grouped)).reshape(-1, 4)
    steps = len(order)
    compact_steps = steps * 7 // 8 if growing else 0
    order_hash = hashlib.sha256()
    losses = []
    calibration = []
    switch_s = 0.0
    gap = None
    for i, group in enumerate(order):
        if i and i == compact_steps:
            mark = clock()
            gap = switch(m, large, mx.array(train[:2, :-1], mx.int32))
            m = large
            mx.eval(m.parameters())
            switch_s = clock() - mark
        first = i == 0 or i == compact_steps
        if first:
            peak = c.lr
            opt = adamw(peak)
            opt.init(m.trainable_parameters())
            mx.eval(opt.state)
            update = make_update(m, opt, c.batch)
        batch = grouped[group].reshape(c.batch, -1)
        order_hash.update(batch.tobytes())
        rows = mx.array(batch, mx.int32)
        decay = 0.55 + 0.45 * math.cos(math.pi * i / (steps - 1))
        if calibrate and first:
            other = grouped[order[(i + 1) % steps]].reshape(c.batch, -1)
            probe = mx.array(other[:8, :-1], mx.int32)
            loss, trace = calibrated_step(m, update, rows, probe, decay)
            peak = trace["peak"]
            calibration.append(dict(step=i + 1, **trace))
        else:
            loss = update(rows, None, mx.array(peak * decay, mx.float32))
        mx.eval(m.parameters(), opt.state, loss)
        losses.append(loss.item())
    smallest = None
    if growing:
        # All ten additional feed-forward output matrices start at zero.
        changed = [mx.abs(b.linear2.weight).max() for b in blocks(m)[CONTEXT.layers :]]
        smallest = mx.stack(changed).min().item()
        if not math.isfinite(smallest) or smallest <= 0:
            raise ValueError("An added layer did not learn")
    scores = evaluate(m, valid)
    mx.synchronize()
    elapsed = clock() - start
    if not math.isfinite(sum(losses)) or not math.isfinite(scores["bpb"]):
        raise FloatingPointError("Non-finite loss")
    weights = flat(m)
    if verbose:
        print(mode, steps, round(elapsed, 3), round(scores["bpb"], 4), flush=True)
    return m, dict(
        seed=seed,
        method=mode,
        base_init=random_hash,
        final=digest(weights),
        parameters=sum(w.size for w in weights.values()),
        steps=steps,
        compact_steps=compact_steps,
        elapsed_s=elapsed,
        build_s=build_s,
        switch_s=switch_s,
        max_logit_gap=gap,
        min_new_output_max=smallest,
        calibration=calibration,
        peak_mlx_bytes=mx.get_peak_memory(),
        epochs=[
            dict(
                epoch=1,
                elapsed_s=elapsed,
                train_nll=float(np.mean(losses)),
                valid=scores,
                order=order_hash.hexdigest(),
            )
        ],
    )
