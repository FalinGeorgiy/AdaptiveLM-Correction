"""Initialize an ordinary byte Transformer from training-only transition counts."""

import math

import numpy as np

WIDTH = 128
CODES = 88
PAIRS = 4 * WIDTH - CODES
PREV = 24
AMP = 4.0


def transitions(windows):
    """Count within-window events. No transition crosses a window boundary."""
    if (
        windows.dtype != np.uint8
        or windows.ndim != 2
        or windows.shape[1] != 129
        or not len(windows)
    ):
        raise ValueError("Expected a nonempty uint8 matrix of 129-byte rows")
    hist = np.bincount(windows[:, :-1].ravel(), minlength=256)
    frequent = np.argsort(-hist, kind="stable")[: CODES - 1]
    ids = np.full(256, CODES - 1, dtype=np.int32)
    ids[frequent] = np.arange(len(frequent))
    big = np.zeros((CODES, 256), dtype=np.int64)
    tri = np.zeros((CODES * CODES, 256), dtype=np.int64)
    for start in range(0, len(windows), 1024):
        w = windows[start : start + 1024]
        tokens = ids[w[:, :-1]]
        big += np.bincount(
            (tokens * 256 + w[:, 1:]).ravel(), minlength=big.size
        ).reshape(big.shape)
        contexts = tokens[:, :-1] * CODES + tokens[:, 1:]
        tri += np.bincount(
            (contexts * 256 + w[:, 2:]).ravel(), minlength=tri.size
        ).reshape(tri.shape)
    uni = (big.sum(0) + 0.5) / (big.sum() + 128)
    bi = (big + 32 * uni) / (big.sum(1, keepdims=True) + 32)
    top = np.argsort(-tri.sum(1), kind="stable")[:PAIRS]
    left, right = divmod(top, CODES)
    conditional = (tri[top] + 16 * bi[right]) / (tri[top].sum(1, keepdims=True) + 16)
    return ids, left, right, np.vstack([bi, conditional])


def previous_codes():
    """Unit vectors with pairwise dot products at most 1/2."""
    rng = np.random.default_rng(413)
    bank = []
    for row in rng.choice([-1.0, 1.0], size=(4096, PREV)) / math.sqrt(PREV):
        if not bank or np.max(np.array(bank) @ row) < 0.500001:
            bank.append(row)
        if len(bank) == CODES:
            return np.array(bank)
    raise RuntimeError("Could not construct previous-byte codes")


def factor(probs):
    """Approximate centered log probabilities with constant-norm hidden states."""
    logits = np.log(probs)
    logits -= logits.mean(axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(logits, full_matrices=False)
    r = CODES - 1
    hidden = u[:, :r] * np.sqrt(s[:r])
    decoder = vt.T[:, :r] * np.sqrt(s[:r])
    norms = (hidden**2).sum(1)
    # Identical logits in every column give a zero readout. Keep a unit
    # hidden state in the unused direction instead of dividing by zero.
    peak = max(float(norms.max()), np.finfo(np.float64).eps)
    # Reserve one direction ignored by the readout for LayerNorm compensation.
    hidden = np.column_stack([hidden, np.sqrt(np.maximum(peak - norms, 0))])
    decoder = np.column_stack([decoder, np.zeros(256)])
    return hidden / math.sqrt(peak), decoder * math.sqrt(peak)


def build(windows):
    """Return initialization arrays using linear layer weights in [out, in] order."""
    ids, left, right, probs = transitions(windows)
    states, decoder = factor(probs)
    q = np.random.default_rng(42).standard_normal((WIDTH, WIDTH))
    q[:, 0] = 1
    # Mutually orthogonal directions perpendicular to the all-ones vector.
    basis = np.linalg.qr(q)[0][:, 1:].T
    token = basis[:CODES]
    prev = basis[CODES : CODES + PREV]
    positions = basis[112:124]
    start, other = basis[124:126]
    code = previous_codes()
    frequency = 2 * math.pi * np.array([1, 4, 13, 27, 42, 61]) / 128
    angle = np.arange(128)[:, None] * frequency
    phase = np.stack([np.cos(angle), np.sin(angle)], axis=2).reshape(
        128, 12
    ) / math.sqrt(6)
    pos = phase @ positions + other
    pos[0] += start - other
    shift = np.zeros((12, 12))
    for j, w in enumerate(frequency):
        a, b = math.cos(w), math.sin(w)
        shift[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = [[a, b], [-b, a]]
    before = math.sqrt((AMP**2 + 2) / WIDTH + 1e-5)
    after = math.sqrt((2 * AMP**2 + 2) / WIDTH + 1e-5)
    # Rotating the query by one position peaks the masked attention at t - 1.
    scale = before * math.sqrt(42 * math.sqrt(32))
    singles = 10 * token * (after / AMP)
    # Each selected pair has its own GELU unit. Suppress pairs at position zero.
    pairs = 20 * ((token[right] + code[left] @ prev) * (after / AMP) - after * start)
    base = states[:CODES] @ token
    delta = states[CODES:] @ token - base[right]
    return dict(
        token=AMP * token[ids],
        pos=pos,
        query=scale * shift @ positions,
        key=scale * positions,
        value=before * code.T @ token,
        out=prev.T,
        w1=np.vstack([singles, pairs]),
        b1=np.repeat([-5.0, -35.0], [CODES, PAIRS]),
        w2=(AMP / 5) * np.vstack([base - token, delta]).T,
        head=decoder @ token * (after / AMP),
    )


def initialize(model, windows):
    """Write trainable weights only. No changes to the forward pass or saved schema."""
    import mlx.core as mx

    if model.prefix.token.weight.shape != (
        256,
        128,
    ) or model.prefix.pos.weight.shape != (128, 128):
        raise ValueError("The initializer requires width 128 and context 128")
    params = {k: mx.array(v, mx.float32) for k, v in build(windows).items()}
    model.prefix.token.weight = params["token"]
    model.prefix.pos.weight = params["pos"]
    model.tail.head.weight = params["head"]
    first, *rest = [*model.prefix.layers, *model.tail.layers]
    attn = first.attention
    for layer, name in [
        (attn.query_proj, "query"),
        (attn.key_proj, "key"),
        (attn.value_proj, "value"),
    ]:
        layer.weight = mx.concatenate(
            [params[name], mx.zeros((32 - len(params[name]), WIDTH)), layer.weight[32:]]
        )
    attn.out_proj.weight = mx.concatenate(
        [params["out"], mx.zeros((WIDTH, WIDTH - PREV))], axis=1
    )
    first.linear1.weight = params["w1"]
    first.linear1.bias = params["b1"]
    first.linear2.weight = params["w2"]
    first.linear2.bias = mx.zeros_like(first.linear2.bias)
    for block in rest:
        block.attention.out_proj.weight = mx.zeros_like(block.attention.out_proj.weight)
        block.linear2.weight = mx.zeros_like(block.linear2.weight)
        block.linear2.bias = mx.zeros_like(block.linear2.bias)
