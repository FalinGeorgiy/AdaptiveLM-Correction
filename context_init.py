"""Fit up to three bytes of history into the existing six Transformer blocks."""

import math

import numpy as np

from count_init import CODES, WIDTH

UNITS = 4 * WIDTH
PAIRS = 2 * UNITS - CODES
TRIPLES = 4 * UNITS
BITS = 12
AMP = 4.0


def _top(keys, targets, size, limit, parent, strength):
    # Avoid a dense [88**3, 256] table. Only allocate target counts for winners.
    freq = np.bincount(keys.ravel(), minlength=size)
    # Rank by the gain over the shorter suffix when one matching target
    # is removed from this context. Keep the parent distribution fixed.
    events, counts = np.unique((keys * 256 + targets).ravel(), return_counts=True)
    ctx, byte = divmod(events, 256)
    base = parent[ctx % len(parent), byte]
    held_out = (counts - 1 + strength * base) / (freq[ctx] - 1 + strength)
    gain = np.bincount(ctx, counts * np.log(held_out / base), minlength=size)
    selected = np.argsort(-gain, kind="stable")[:limit]
    loc = np.full(size, limit, dtype=np.int32)
    loc[selected] = np.arange(limit)
    totals = np.bincount(loc[ctx] * 256 + byte, counts, minlength=(limit + 1) * 256)
    counts = totals[:-256].reshape(limit, 256)
    probabilities = (counts + strength * parent[selected % len(parent)]) / (
        freq[selected, None] + strength
    )
    return selected, probabilities


def transitions(windows):
    if (
        windows.dtype != np.uint8
        or windows.ndim != 2
        or windows.shape[1] != 129
        or not len(windows)
    ):
        raise ValueError("Expected a nonempty uint8 matrix of 129-byte rows")
    hist = np.bincount(windows[:, :-1].ravel(), minlength=256)
    ids = np.full(256, CODES - 1, dtype=np.int32)
    ids[np.argsort(-hist, kind="stable")[: CODES - 1]] = np.arange(CODES - 1)
    x = ids[windows[:, :-1]]
    counts = np.bincount(
        (x * 256 + windows[:, 1:]).ravel(), minlength=CODES * 256
    ).reshape(CODES, 256)
    uni = (counts.sum(0) + 0.5) / (counts.sum() + 128)
    bi = (counts + 32 * uni) / (counts.sum(1, keepdims=True) + 32)
    keys = x[:, :-1] * CODES + x[:, 1:]
    two, pairs = _top(keys, windows[:, 2:], CODES**2, PAIRS, bi, 12)
    suffix = np.arange(CODES**2) % CODES
    suffix[two] = CODES + np.arange(PAIRS)
    lower = np.vstack([bi, pairs])
    three, triples = _top(
        x[:, :-2] * (CODES**2) + keys[:, 1:],
        windows[:, 3:],
        CODES**3,
        TRIPLES,
        lower[suffix],
        8,
    )
    return ids, two, three, np.vstack([lower, triples])


def indexes(table, inputs):
    """Exact context lookup for the standalone statistical control."""
    ids, two, three, _ = table
    x = ids[inputs]
    idx = x.copy()
    for depth, contexts, offset in [(2, two, CODES), (3, three, CODES + PAIRS)]:
        if x.shape[1] < depth:
            break
        keys = x[:, : x.shape[1] - depth + 1].copy()
        for j in range(1, depth):
            keys = keys * CODES + x[:, j : j + keys.shape[1]]
        mapping = np.full(CODES**depth, -1, dtype=np.int32)
        mapping[contexts] = offset + np.arange(len(contexts))
        found = mapping[keys]
        np.copyto(idx[:, depth - 1 :], found, where=found >= 0)
    return idx


def codes():
    """Deterministic unit vectors with pairwise similarity at most 1/2."""
    n = np.arange(2**BITS)[:, None]
    signs = 2 * ((n >> np.arange(BITS)) & 1) - 1
    bank = np.empty((CODES, BITS))
    size = 0
    for v in np.random.default_rng(413).permutation(signs):
        if size and (bank[:size] @ v).max() > BITS / 2:
            continue
        bank[size] = v
        size += 1
        if size == CODES:
            return bank / math.sqrt(BITS)
    raise RuntimeError("Insufficient byte codes")


def _attention(phase, positions, markers, raw, slots):
    # Head 0 reads t-1, head 1 reads t-2, head 2 clears the positional
    # channels for the readout. At t=1, redirect the second head to t=0.
    sd = math.sqrt((AMP**2 + 2) / WIDTH + 1e-5)
    scale = sd * math.sqrt(42 * math.sqrt(32))
    q, k, v, o = np.zeros((4, WIDTH, WIDTH))
    for head, lag in enumerate([1, 2, 0]):
        region = slice(head * 32, head * 32 + 12)
        rotation = np.linalg.lstsq(phase, np.roll(phase, lag, axis=0), rcond=None)[0].T
        query = rotation @ positions
        if lag == 2:
            query += np.outer(phase[0] - phase[-1], markers[1])
        q[region] = scale * query
        k[region] = scale * positions
        v[region] = sd * (raw if lag else positions)
        o[:, region] = (slots[lag] if lag else -positions).T
    return q, k, v, o


def factor(probs):
    """Project onto 87 logit directions via the smaller 256 x 256 Gram matrix."""
    logits = np.log(probs)
    logits -= logits.mean(axis=1, keepdims=True)
    _, vectors = np.linalg.eigh(logits.T @ logits)
    decoder = vectors[:, -(CODES - 1) :]
    hidden = logits @ decoder
    norms = (hidden**2).sum(axis=1)
    peak = max(float(norms.max()), np.finfo(float).eps)
    # The last component fixes LayerNorm scale without affecting any logit.
    hidden = np.column_stack([hidden, np.sqrt(np.maximum(peak - norms, 0))])
    decoder = np.column_stack([decoder, np.zeros(256)])
    return hidden / math.sqrt(peak), decoder * math.sqrt(peak)


def build(windows):
    ids, two, three, probs = transitions(windows)
    h, decoder = factor(probs)
    q = np.random.default_rng(42).standard_normal((WIDTH, WIDTH))
    q[:, 0] = 1
    basis = np.linalg.qr(q)[0][:, 1:].T
    slots = basis[:36].reshape(3, BITS, WIDTH)
    markers = basis[36:39]
    latent = basis[39:]
    positions = latent[:12]
    angles = (
        np.arange(128)[:, None] * (2 * math.pi / 128) * np.array([1, 4, 13, 27, 42, 61])
    )
    phase = np.stack([np.cos(angles), np.sin(angles)], axis=2).reshape(
        128, 12
    ) / math.sqrt(6)
    pos = phase @ positions + markers[np.minimum(np.arange(128), 2)]
    vectors = codes() @ slots
    attn = _attention(phase, positions, markers, slots[0], slots)
    state = h @ latent
    parent = np.arange(CODES**2) % CODES
    parent[two] = CODES + np.arange(PAIRS)
    delta = state.copy()
    delta[CODES : CODES + PAIRS] -= state[two % CODES]
    delta[CODES + PAIRS :] -= state[parent[three % (CODES**2)]]
    # Before the first MLP the three code slots and one marker are active.
    # Later MLPs also see a unit-length readout in the latent subspace.
    s0 = math.sqrt((3 * AMP**2 + 1) / WIDTH + 1e-5)
    s1 = math.sqrt((4 * AMP**2 + 1) / WIDTH + 1e-5)
    keys = np.concatenate([np.arange(CODES), two, three])
    depth = np.repeat([1, 2, 3], [CODES, PAIRS, TRIPLES])
    w1 = vectors[0, keys % CODES] / AMP
    for j in (1, 2):
        take = depth > j
        w1[take] += vectors[j, (keys[take] // CODES**j) % CODES] / AMP - markers[j - 1]
    w1[:UNITS] *= s0
    w1[UNITS:] *= s1
    return dict(
        token=AMP * vectors[0, ids],
        pos=pos,
        attention=attn,
        w1=24 * w1,
        b1=6 - 24 * depth,
        w2=(AMP / 6) * delta.T,
        head=decoder @ latent * (s1 / AMP),
    )


def initialize(model, windows):
    import mlx.core as mx

    if model.prefix.token.weight.shape != (
        256,
        WIDTH,
    ) or model.prefix.pos.weight.shape != (128, WIDTH):
        raise ValueError("Expected context and width 128")
    blocks = [*model.prefix.layers, *model.tail.layers]
    if len(blocks) != 6:
        raise ValueError("Expected six blocks")

    def arr(x):
        return mx.array(x, mx.float32)

    p = build(windows)
    model.prefix.token.weight = arr(p["token"])
    model.prefix.pos.weight = arr(p["pos"])
    model.tail.head.weight = arr(p["head"])
    a = blocks[0].attention
    q, k, v, o = p["attention"]
    # Leave the fourth head's inputs trainable with their original random start.
    for layer, matrix in [(a.query_proj, q), (a.key_proj, k), (a.value_proj, v)]:
        layer.weight = mx.concatenate([arr(matrix[:96]), layer.weight[96:]])
    a.out_proj.weight = arr(o)
    for i, block in enumerate(blocks):
        sl = slice(UNITS * i, UNITS * (i + 1))
        block.linear1.weight = arr(p["w1"][sl])
        block.linear1.bias = arr(p["b1"][sl])
        block.linear2.weight = arr(p["w2"][:, sl])
        block.linear2.bias = mx.zeros_like(block.linear2.bias)
        if i:
            block.attention.out_proj.weight = mx.zeros_like(
                block.attention.out_proj.weight
            )
