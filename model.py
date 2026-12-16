"""Small causal Transformer. A batch has four groups of independent sequences."""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


@dataclass(frozen=True)
class Config:
    width: int = 128
    layers: int = 6
    split: int = 4
    context: int = 128
    batch: int = 32
    epochs: int = 12
    warm: int = 3
    lr: float = 0.002
    max_age: int = 3
    weight_limit: float = 0.22
    activation_limit: float = 0.60

    def __post_init__(self):
        if not (
            0 < self.split < self.layers
            and self.width > 0
            and self.width % 4 == 0
            and self.batch > 0
            and self.batch % 4 == 0
            and 1 <= self.warm < self.epochs
            and self.max_age >= 1
            and self.context > 0
            and min(self.lr, self.activation_limit, self.weight_limit) > 0
        ):
            raise ValueError("Invalid architecture or schedule")


def block(width):
    return nn.TransformerEncoderLayer(
        width, 4, 4 * width, dropout=0.0, activation=nn.gelu, norm_first=True
    )


class Prefix(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.token = nn.Embedding(256, c.width)
        self.pos = nn.Embedding(c.context, c.width)
        self.layers = [block(c.width) for _ in range(c.split)]

    def __call__(self, x):
        h = self.token(x) + self.pos(mx.arange(x.shape[-1]))
        for layer in self.layers:
            h = layer(h, "causal")
        return h


class Tail(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = [block(c.width) for _ in range(c.layers - c.split)]
        self.ln = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, 256, bias=False)

    def __call__(self, h):
        for layer in self.layers:
            h = layer(h, "causal")
        return self.head(self.ln(h))


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.prefix = Prefix(c)
        self.tail = Tail(c)

    def __call__(self, x):
        return self.tail(self.prefix(x))


def objective(m, b, old, fresh, write=False):
    """First 'fresh' rows are a random subset. Rescale just their lower-layer gradients."""
    if fresh:
        h = m.prefix(b[:fresh, :-1])
        new = mx.stop_gradient(h)
        if fresh < len(b):
            if old is None or len(old) != len(b) - fresh:
                raise ValueError("Cache/batch shape mismatch")
            # Identity forward. A factor B/F in the backward compensates for sampling.
            h = h + (len(b) / fresh - 1.0) * (h - new)
            h = mx.concatenate((h, mx.stop_gradient(old)), axis=0)
    else:
        if old is None or len(old) != len(b):
            raise ValueError("Missing frozen cache")
        h = mx.stop_gradient(old)
        new = None
    z = m.tail(h)
    loss = nn.losses.cross_entropy(z, b[:, 1:], reduction="mean")
    return (loss, new) if write else loss


def make_update(m, opt, fresh, write=False, frozen=False):
    def loss(b, old):
        return objective(m, b, old, fresh, write)

    vg = nn.value_and_grad(m, loss)
    state = [m.state, opt.state]

    def update(b, old, lr):
        opt.learning_rate = lr
        value, g = vg(b, old)
        if frozen:
            g = {"tail": g["tail"]}
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(m, g)
        return value

    return mx.compile(update, inputs=state, outputs=state)


def matrices(prefix):
    items = {"embed": [prefix.token.weight, prefix.pos.weight]}
    for i, layer in enumerate(prefix.layers):
        items[str(i)] = [p for _, p in tree_flatten(layer.parameters()) if p.ndim == 2]
    return items


def relative_l2(pairs):
    num = sum(mx.sum(mx.square(a - b)) for a, b in pairs)
    den = sum(mx.sum(mx.square(b)) for _, b in pairs)
    return mx.sqrt(num / (den + 1e-12))


def drift(m, ref, probe, old):
    # Compare current output and cache on the same examples. No held-out input.
    now = matrices(m.prefix)
    changes = [relative_l2(list(zip(now[k], ref[k], strict=True))) for k in ref]
    changes.append(relative_l2([(m.prefix(probe[:, :-1]), old)]))
    values = mx.stack(changes).tolist()
    return dict(weights=dict(zip(ref, values[:-1], strict=True)), activation=values[-1])


def gate(c, sample, age):
    risk = max(
        max(sample["weights"].values()) / c.weight_limit,
        sample["activation"] / c.activation_limit,
    )
    if not math.isfinite(risk) or age >= c.max_age or risk >= 1:
        return 4
    if risk >= 0.65:
        return 2
    return 1


def diagnostic(m, b, old, fresh):
    """Untimed comparison before clipping and AdamW, on the very same state."""

    def calc(old, n):
        return nn.value_and_grad(m, lambda: objective(m, b, old, n))()

    full_loss, full = calc(None, len(b))
    sample_loss, approx = calc(old, fresh)
    out = {"nll_gap": (sample_loss - full_loss).item()}
    for part in ["prefix", "tail", "all"]:

        def flat(g):
            return mx.concatenate(
                [
                    v.reshape(-1)
                    for _, v in tree_flatten(g if part == "all" else g[part])
                ]
            )

        a, bv = flat(approx), flat(full)
        error = relative_l2([(a, bv)])
        cosine = mx.sum(a * bv) / (mx.linalg.norm(a) * mx.linalg.norm(bv) + 1e-12)
        out[part] = dict(relative_l2=error.item(), cosine=cosine.item())
    return out


def evaluate(m, rows, chunk=32):
    tot = correct = 0
    for i in range(0, len(rows), chunk):
        b = mx.array(rows[i : i + chunk], mx.int32)
        z = m(b[:, :-1])
        loss = nn.losses.cross_entropy(z, b[:, 1:], reduction="sum")
        acc = (z.argmax(-1) == b[:, 1:]).sum()
        mx.eval(loss, acc)
        tot += loss.item()
        correct += acc.item()
    n = len(rows) * (rows.shape[1] - 1)
    return dict(bpb=tot / (math.log(2) * n), accuracy=correct / n, tokens=n)
