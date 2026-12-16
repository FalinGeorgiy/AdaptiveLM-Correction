"""Experimental drift estimation and a straight-through approximate VJP for stale rows."""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from model import objective, relative_l2

MODES = ("adaptive", "shift", "project", "transport", "unscaled", "combined")


def sketch(m):
    """Fixed sample of prefix weights before the AdamW step, no gradient through history."""
    p = m.prefix
    matrices = [p.token.weight, p.pos.weight]
    for layer in p.layers:
        matrices.extend([layer.attention.out_proj.weight, layer.linear2.weight])
    return mx.stop_gradient(mx.concatenate([w[::16, :].reshape(-1) for w in matrices]))


def projection(now, history, groups):
    """Per-stale-group projection on the fresh groups' average displacement."""
    change = now[None, :] - history
    direction = change[:groups].mean(axis=0)
    den = mx.sum(direction * direction)
    coeff = mx.sum(change[groups:] * direction, axis=1) / (den + 1e-12)
    return mx.clip(coeff, 0.0, 1.5)


def pool(values, tokens, lookup, shrink=4.0):
    """A smoothed conditional mean for the 256 input byte values."""
    x = values.reshape(-1, values.shape[-1])
    ids = tokens.reshape(-1)
    sums = mx.zeros((256, x.shape[1]), dtype=x.dtype).at[ids].add(x)
    counts = (
        mx.zeros((256, 1), dtype=x.dtype)
        .at[ids]
        .add(mx.ones((len(ids), 1), dtype=x.dtype))
    )
    return ((sums + shrink * x.mean(axis=0, keepdims=True)) / (counts + shrink))[lookup]


def corrected(m, b, old, history, n, mode, mix=0.8, shrink=4.0):
    """Inputs and cached activations have identical window order, including live rows."""
    if mode not in MODES[1:] or len(b) % 4 or n not in (len(b) // 4, len(b) // 2):
        raise ValueError("Invalid partial update")
    if len(old) != len(b) or (
        mode in ("project", "combined") and (history is None or len(history) != 4)
    ):
        raise ValueError("Incorrect cache layout")
    old = mx.stop_gradient(old)
    if history is not None:
        history = mx.stop_gradient(history)
    x = b[:, :-1]
    h = m.prefix(x[:n])
    stop = mx.stop_gradient(h)
    tile = len(b) // 4
    now = sketch(m) if mode in ("project", "combined") else mx.array(0.0)
    coeff = (
        projection(now, history, n // tile) if mode in ("project", "combined") else None
    )
    stale = old[n:]
    transport = mode in ("transport", "unscaled", "combined")
    gamma = mix if transport else 0.0
    # A single token-pool computes both the forward correction and the backward path.
    response = pool(h - old[:n], x[:n], x[n:], shrink)
    center = mx.stop_gradient(response)
    if mode != "transport":
        residual = center
        if coeff is not None:
            residual = (
                residual.reshape(len(coeff), tile, *residual.shape[1:])
                * coeff[:, None, None, None]
            ).reshape(residual.shape)
        stale = stale + residual
    if transport:
        # Zero forward. Route part of the stale-row VJP to token-matched fresh positions.
        stale = stale + gamma * (response - center)
    live = h + (len(b) / n - 1.0) * (1 - gamma) * (h - stop)
    end = mx.concatenate([live, stale], axis=0)
    loss = nn.losses.cross_entropy(m.tail(end), b[:, 1:], reduction="mean")
    return loss, stop, now


def make_step(m, opt, n, mode, write, keep, mix=0.8, shrink=4.0):
    def loss(b, h, history):
        if n < len(b):
            if mode == "adaptive":
                value, new = objective(m, b, h[n:] if keep else h, n, True)
                return value, new, sketch(m) if keep else mx.array(0.0)
            val, new, now = corrected(m, b, h, history, n, mode, mix, shrink)
            if keep and mode not in ("combined", "project"):
                now = sketch(m)
            return val, new, now
        value, new = objective(m, b, None, n, True)
        return (
            value,
            new if write else mx.array(0.0),
            sketch(m) if keep else mx.array(0.0),
        )

    vg = nn.value_and_grad(m, loss)
    state = [m.state, opt.state]

    def step(b, h, history, lr):
        opt.learning_rate = lr
        values, g = vg(b, h, history)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(m, g)
        return values

    return mx.compile(step, inputs=state, outputs=state)


def vec(g):
    return mx.concatenate([v.reshape(-1) for _, v in tree_flatten(g)])


def audit(m, b, old, history, n, methods=MODES, mix=0.8, shrink=4.0):
    """Counterfactuals evaluated at identical parameter and cache states, after timing."""

    def calc(fn):
        return nn.value_and_grad(m, fn)()

    full_loss, full = calc(lambda: objective(m, b, None, len(b)))
    actual = m.prefix(b[:, :-1])
    x = b[:, :-1]
    err = pool(actual[:n] - old[:n], x[:n], x[n:], shrink)
    tile = len(b) // 4
    a = projection(sketch(m), history, n // tile)
    weighted = (
        err.reshape(len(a), tile, *err.shape[1:]) * a[:, None, None, None]
    ).reshape(err.shape)
    out = {
        "n": n,
        "alpha": a.tolist(),
        "hidden_relative_l2": {
            key: relative_l2([(val, actual[n:])]).item()
            for key, val in [
                ("adaptive", old[n:]),
                ("shift", old[n:] + err),
                ("project", old[n:] + weighted),
            ]
        },
    }
    for key in methods:
        if key == "adaptive":
            loss, g = calc(lambda: objective(m, b, old[n:], n))
        else:
            loss, g = calc(
                lambda k=key: corrected(m, b, old, history, n, k, mix, shrink)[0]
            )
        entry = dict(loss_gap=(loss - full_loss).item())
        for part in ["prefix", "tail", "all"]:
            u = vec(g if part == "all" else g[part])
            v = vec(full if part == "all" else full[part])
            entry[part] = dict(
                cosine=(
                    mx.sum(u * v) / (mx.linalg.norm(u) * mx.linalg.norm(v) + 1e-12)
                ).item(),
                relative_l2=relative_l2([(u, v)]).item(),
            )
        out[key] = entry
    return out
