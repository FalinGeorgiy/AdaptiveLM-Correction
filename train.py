"""One training loop shared by full, frozen, sampled and adaptive controls."""

import hashlib
import math
from time import perf_counter as clock

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from correction import MODES, make_step
from correction import audit as inspect_step
from model import LM, Config, drift, evaluate, gate, matrices

METHODS = ("full", *MODES)


def flat(m):
    return dict(tree_flatten(m.parameters()))


def digest(w):
    obj = hashlib.sha256()
    for k, t in sorted(w.items()):
        obj.update(k.encode())
        obj.update(np.asarray(t).tobytes())
    return obj.hexdigest()


def validate(rows, c):
    if (
        rows.ndim != 2
        or rows.shape[1] != c.context + 1
        or rows.dtype != np.uint8
        or len(rows) < c.batch
        or len(rows) % c.batch
    ):
        raise ValueError("Expected complete batches of uint8 byte windows")


def fit(
    train,
    valid,
    method,
    seed,
    c=Config(),
    audit=False,
    verbose=False,
    mix=0.8,
    shrink=4.0,
    schedule=None,
):
    validate(train, c)
    if method not in METHODS:
        raise ValueError(method)
    if (
        not len(valid)
        or valid.ndim != 2
        or valid.shape[1] != c.context + 1
        or valid.dtype != np.uint8
    ):
        raise ValueError("Invalid validation data")
    if set(map(bytes, train)) & set(map(bytes, valid)):
        raise ValueError("Overlapping train/validation windows")
    if not 0 <= mix <= 1 or not shrink > 0:
        raise ValueError("Invalid compensation")
    if schedule is not None and (
        len(schedule) != c.epochs
        or set(schedule) - {1, 2, 4}
        or schedule[: c.warm] != [4] * c.warm
        or method == "full"
    ):
        raise ValueError("Invalid schedule")
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    m = LM(c)
    opt = optim.AdamW(learning_rate=c.lr, weight_decay=0.01, bias_correction=True)
    opt.init(m.trainable_parameters())
    tile = c.batch // 4
    n = len(train) // tile
    tiles = [
        mx.array(x, mx.int32) for x in np.split(train[rng.permutation(len(train))], n)
    ]
    mx.eval(m.parameters(), opt.state, tiles)
    init = digest(flat(m))
    steps = c.epochs * n // 4
    cached = method != "full"
    record = cached and (audit or method in ("combined", "project"))
    snapshots = {}
    cache = {}
    stamps = {}
    checks = []
    proof = None
    warm_state = None
    logs = []
    functions = {}
    reference = None
    last_full = 0
    mx.synchronize()
    mx.reset_peak_memory()
    start = clock()
    t = 0
    for epoch in range(1, c.epochs + 1):
        if epoch == c.warm + 1:
            warm_state = flat(m)
        order = rng.permutation(n).tolist()
        measure = None
        count = 4
        if cached and epoch > c.warm:
            oldest = min(order, key=stamps.get)
            measure = drift(m, reference, tiles[oldest], cache[oldest])
            count = (
                gate(c, measure, epoch - last_full)
                if schedule is None
                else schedule[epoch - 1]
            )
        if cached and count == 4 and epoch >= c.warm:
            reference = matrices(m.prefix)
            last_full = epoch
        losses = []
        for i in range(0, n, 4):
            group = order[i : i + 4]
            t += 1
            lr = (
                c.lr
                * min(1.0, t / 8)
                * (0.55 + 0.45 * math.cos(math.pi * (t - 1) / max(1, steps - 1)))
            )
            write = cached and epoch >= c.warm
            keep = record and write
            fresh = count * tile
            b = mx.concatenate([tiles[j] for j in group])
            if count != 4:
                hist = mx.stack([snapshots[j] for j in group]) if record else None
                old = (
                    mx.concatenate([cache[j] for j in group])
                    if record or method != "adaptive"
                    else mx.concatenate([cache[j] for j in group[count:]])
                )
            else:
                old, hist = None, None
            key = fresh, write, keep
            if key not in functions:
                functions[key] = make_step(
                    m, opt, fresh, method, write, keep, mix, shrink
                )
            if audit and i == 0 and count < 4:
                checks.append((epoch, flat(m), b, old, hist, fresh))
            trace = i == 0 and count < 4 and proof is None
            if trace:
                before = flat(m)
            loss, h, snap = functions[key](b, old, hist, mx.array(lr, mx.float32))
            if write:
                parts = mx.split(h, count) if count > 1 else [h]
                for j, p in zip(group[:count], parts, strict=True):
                    cache[j] = p
                    stamps[j] = epoch
                    if keep:
                        snapshots[j] = snap
            else:
                parts = []
            mx.eval(m.parameters(), opt.state, loss, parts, snap)
            if trace:
                proof = (before, flat(m), epoch)
            losses.append(loss.item())
        valid_scores = evaluate(m, valid)
        if not math.isfinite(valid_scores["bpb"]) or not math.isfinite(sum(losses)):
            raise FloatingPointError("Non-finite training loss")
        log = dict(
            epoch=epoch,
            elapsed_s=clock() - start,
            train_nll=float(np.mean(losses)),
            valid=valid_scores,
            fresh_fraction=count / 4,
            measured=measure,
            cache_bytes=sum(h.nbytes for h in cache.values()),
            history_bytes=sum(
                v.nbytes for v in {id(v): v for v in snapshots.values()}.values()
            ),
            oldest_age=epoch - min(stamps.values()) if stamps else None,
        )
        logs.append(log)
        if verbose:
            print(
                method,
                epoch,
                round(log["elapsed_s"], 3),
                round(valid_scores["bpb"], 4),
                count,
                (
                    round(max(measure["weights"].values()), 3),
                    round(measure["activation"], 3),
                )
                if measure
                else "",
                flush=True,
            )
    mx.synchronize()
    elapsed = clock() - start
    peak = mx.get_peak_memory()
    w = flat(m)
    result = dict(
        seed=seed,
        method=method,
        init=init,
        final=digest(w),
        steps=steps,
        elapsed_s=elapsed,
        peak_mlx_bytes=peak,
        parameters=sum(a.size for a in w.values()),
        prefix_parameters=sum(v.size for k, v in w.items() if k.startswith("prefix.")),
        epochs=logs,
        audits=[],
    )

    def group_changes(before, after):
        groups = (
            ["prefix.token.", "prefix.pos."]
            + [f"prefix.layers.{i}." for i in range(c.split)]
            + [f"tail.layers.{i}." for i in range(c.layers - c.split)]
            + ["tail.ln.", "tail.head."]
        )
        return {
            k: digest({n: v for n, v in before.items() if n.startswith(k)})
            != digest({n: v for n, v in after.items() if n.startswith(k)})
            for k in groups
        }

    result["after_warm_changed"] = group_changes(warm_state, w)
    if proof:
        result["first_partial_changed"] = group_changes(*proof[:2])
        result["first_partial_epoch"] = proof[2]
    if checks:
        other = LM(c)
        for ep, params, b, old, hist, fresh in checks:
            other.load_weights(list(params.items()))
            result["audits"].append(
                dict(
                    epoch=ep,
                    **inspect_step(other, b, old, hist, fresh, mix=mix, shrink=shrink),
                )
            )
    return m, result
