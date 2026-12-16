"""Sparse four- or eight-byte suffix prior for a 256-wide standard pre-norm LM."""

import math
from dataclasses import replace

import numpy as np

from context_init import AMP, BITS, CODES, codes
from count_train import CONTEXT

MID = replace(CONTEXT, width=256)
SLOTS = 4 * MID.width
BUDGET = (CODES, SLOTS - CODES, 2 * SLOTS, 3 * SLOTS)


LONG_BUDGET = (*BUDGET, SLOTS * 2, SLOTS * 2, SLOTS * 2, SLOTS * 2)
LONG = replace(MID, layers=1 + sum(LONG_BUDGET) // SLOTS)


def lookup(keys, tables):
    """Longest retained suffix, with no dense 88**4 index."""
    result = keys % CODES
    start = CODES
    for depth, contexts in enumerate(tables[1:], 2):
        suffix = keys % (CODES**depth)
        idx = np.searchsorted(contexts, suffix).clip(0, len(contexts) - 1)
        result = np.where(contexts[idx] == suffix, start + idx, result)
        start += len(contexts)
    return result


def estimate(rows, *, extended=False):
    budget = LONG_BUDGET if extended else BUDGET
    strengths = (12, 8, 6, 5, 4, 4, 4)[: len(budget) - 1]
    if (
        rows.dtype != np.uint8
        or rows.ndim != 2
        or rows.shape[1] != 129
        or not len(rows)
    ):
        raise ValueError("Expected uint8 training windows")
    freq = np.bincount(rows[:, :-1].ravel(), minlength=256)
    ids = np.full(256, CODES - 1, dtype=np.int64)
    ids[np.argsort(-freq, kind="stable")[: CODES - 1]] = np.arange(CODES - 1)
    x = ids[rows[:, :-1]]
    keys = x
    totals = np.bincount(
        (x * 256 + rows[:, 1:]).ravel(), minlength=CODES * 256
    ).reshape(CODES, 256)
    base = (totals.sum(0) + 0.5) / (totals.sum() + 128)
    probs = (totals + 32 * base) / (totals.sum(1, keepdims=True) + 32)
    tables = [np.arange(CODES)]
    parents = [np.full(CODES, -1)]
    for depth, strength in enumerate(strengths, 2):
        keys = keys[:, :-1] * CODES + x[:, depth - 1 :]
        unique, inv, n = np.unique(
            keys.ravel(), return_inverse=True, return_counts=True
        )
        par = lookup(unique, tables)
        events, cnt = np.unique(inv * 256 + rows[:, depth:].ravel(), return_counts=True)
        ctx, y = divmod(events, 256)
        prior = probs[par[ctx], y]
        p = (cnt - 1 + strength * prior) / (n[ctx] - 1 + strength)
        gain = np.bincount(ctx, cnt * np.log(p / prior), minlength=len(n))
        best = np.argsort(-gain, kind="stable")[: budget[depth - 1]]
        keep = np.sort(best[gain[best] > 0])
        if not len(keep):
            break
        which = np.full(len(n), len(keep))
        which[keep] = np.arange(len(keep))
        counts = np.zeros((len(keep) + 1, 256))
        counts[which[ctx], y] = cnt
        values = (counts[:-1] + strength * probs[par[keep]]) / (
            n[keep, None] + strength
        )
        probs = np.vstack((probs, values))
        tables.append(unique[keep])
        parents.append(par[keep])
    return ids, tables, np.concatenate(parents), probs


def indices(ids, tables, inputs):
    x = ids[inputs]
    idx = x.copy()
    keys = x
    for depth in range(2, min(len(tables), x.shape[1]) + 1):
        keys = keys[:, :-1] * CODES + x[:, depth - 1 :]
        idx[:, depth - 1 :] = lookup(keys, tables[:depth])
    return idx


def build(rows, *, extended=False):
    ids, tables, parents, probs = estimate(rows, extended=extended)
    history = 8 if extended else 4
    width = MID.width
    basis = np.random.default_rng(42).standard_normal((width, width))
    basis[:, 0] = 1
    basis = np.linalg.qr(basis)[0][:, 1:].T
    end = history * BITS
    slots = basis[:end].reshape(history, BITS, width)
    markers = basis[end : end + history]
    latent = basis[end + history :]
    positions = latent[:BITS]
    angles = (
        np.arange(128)[:, None] * (2 * math.pi / 128) * np.array([1, 4, 13, 27, 42, 61])
    )
    phase = np.stack([np.cos(angles), np.sin(angles)], axis=2).reshape(
        128, BITS
    ) / math.sqrt(6)
    pos = phase @ positions + markers[np.minimum(np.arange(128), history - 1)]
    vectors = codes() @ slots
    # Keep position channels until the last head removes them. Each earlier
    # attention layer adds four orthogonal byte vectors of length AMP.
    attention = []
    for offset in range(0, history, 4):
        sd = math.sqrt(((1 + offset) * AMP**2 + 2) / width + 1e-5)
        scale = sd * math.sqrt(42 * math.sqrt(width // 4))
        q, k, v, o = np.zeros((4, width, width))
        for head in range(4):
            lag = (1 + offset + head) % history
            sl = slice(head * 64, head * 64 + BITS)
            rotation = np.linalg.lstsq(phase, np.roll(phase, lag, axis=0), rcond=None)[
                0
            ].T
            query = rotation @ positions
            for t in range(1, lag):
                query += np.outer(phase[0] - phase[t - lag], markers[t])
            q[sl] = scale * query
            k[sl] = scale * positions
            v[sl] = sd * (slots[0] if lag else positions)
            o[:, sl] = (slots[lag] if lag else -positions).T
        attention.append((q, k, v, o))

    # Project log probabilities in proportion to actual training lookup counts.
    z = np.log(probs)
    z -= z.mean(1, keepdims=True)
    freq = np.bincount(indices(ids, tables, rows[:, :-1]).ravel(), minlength=len(z))
    _, directions = np.linalg.eigh(z.T @ (z * (1 + freq[:, None])))
    decoder = directions[:, -(len(latent) - 1) :]
    hidden = z @ decoder
    norms = (hidden**2).sum(1)
    peak = max(float(norms.max()), 1e-12)
    hidden = np.column_stack([hidden, np.sqrt(np.maximum(peak - norms, 0))])
    state = hidden @ latent / math.sqrt(peak)
    delta = state.copy()
    delta[CODES:] -= state[parents[CODES:]]
    keys = np.concatenate(tables)
    depth = np.repeat(np.arange(1, len(tables) + 1), list(map(len, tables)))
    s0 = math.sqrt((history * AMP**2 + 1) / width + 1e-5)
    s1 = math.sqrt(((history + 1) * AMP**2 + 1) / width + 1e-5)
    w = vectors[0, keys % CODES] / AMP
    for j in range(1, history):
        take = depth > j
        w[take] += vectors[j, (keys[take] // CODES**j) % CODES] / AMP - markers[j - 1]
    w[:SLOTS] *= s0
    w[SLOTS:] *= s1
    return dict(
        token=AMP * vectors[0, ids],
        pos=pos,
        attention=attention,
        head=decoder @ latent[:-1] * (math.sqrt(peak) * s1 / AMP),
        w1=24 * w,
        b1=6 - 24 * depth,
        w2=(AMP / 6) * delta.T,
    )


def initialize(model, rows, *, extended=False):
    import mlx.core as mx

    from grow import blocks

    layers = LONG.layers if extended else MID.layers
    if model.prefix.token.weight.shape != (256, 256) or len(blocks(model)) != layers:
        raise ValueError(f"Expected {layers} blocks of width 256")
    p = build(rows, extended=extended)

    def arr(x):
        return mx.array(x, mx.float32)

    model.prefix.token.weight = arr(p["token"])
    model.prefix.pos.weight = arr(p["pos"])
    model.tail.head.weight = arr(p["head"])
    for i, b in enumerate(blocks(model)):
        a = b.attention
        if i < len(p["attention"]):
            for proj, value in zip(
                (a.query_proj, a.key_proj, a.value_proj, a.out_proj),
                p["attention"][i],
                strict=True,
            ):
                proj.weight = arr(value)
        else:
            a.out_proj.weight = mx.zeros_like(a.out_proj.weight)
        j = i + 1 - len(p["attention"])
        sl = slice(max(0, j) * SLOTS, (j + 1) * SLOTS)
        n = len(p["b1"][sl])
        # Spare features retain random inputs and start with zero output.
        if n:
            b.linear1.weight = mx.concatenate([arr(p["w1"][sl]), b.linear1.weight[n:]])
            b.linear1.bias = mx.concatenate([arr(p["b1"][sl]), b.linear1.bias[n:]])
        b.linear2.weight = arr(np.pad(p["w2"][:, sl], ((0, 0), (0, SLOTS - n))))
        b.linear2.bias = mx.zeros_like(b.linear2.bias)
