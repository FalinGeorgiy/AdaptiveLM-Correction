"""Embed the compact three-byte predictor in a larger, fully trainable LM."""

import numpy as np

from context_init import UNITS, WIDTH, build


def expand(p, width):
    """Repeat residual coordinates, averaging them back at every projection."""
    if width < WIDTH or width % WIDTH:
        raise ValueError("Width must be a positive multiple of 128")
    copies = width // WIDTH

    def read(w):
        return np.tile(w, (1, copies)) / copies

    q, k, v, out = p["attention"]
    # Preserve q @ k.T / sqrt(head_dim) in the wider attention heads.
    heads = np.arange(3)[:, None] * (width // 4) + np.arange(WIDTH // 4)
    indices = heads.ravel()
    projections = []
    for weight, scale in [(q, copies**0.25), (k, copies**0.25), (v, 1)]:
        matrix = np.zeros((width, width))
        matrix[indices] = scale * read(weight[: len(indices)])
        projections.append(matrix)
    output = np.zeros((width, width))
    output[:, indices] = np.tile(out[:, : len(indices)], (copies, 1))
    return dict(
        token=np.tile(p["token"], (1, copies)),
        pos=np.tile(p["pos"], (1, copies)),
        head=read(p["head"]),
        attention=(*projections, output),
        w1=read(p["w1"]),
        b1=p["b1"],
        w2=np.tile(p["w2"], (copies, 1)),
    )


def initialize(model, windows):
    import mlx.core as mx

    blocks = [*model.prefix.layers, *model.tail.layers]
    width = model.prefix.token.weight.shape[1]
    if len(blocks) < 6 or model.prefix.pos.weight.shape[0] != 128:
        raise ValueError("Expected at least six blocks and 128 positions")
    wide = expand(build(windows), width)

    def arr(x):
        return mx.array(x, mx.float32)

    model.prefix.token.weight = arr(wide["token"])
    model.prefix.pos.weight = arr(wide["pos"])
    model.tail.head.weight = arr(wide["head"])
    a = blocks[0].attention
    projections = [a.query_proj, a.key_proj, a.value_proj, a.out_proj]
    for layer, weight in zip(projections, wide["attention"], strict=True):
        if layer is a.out_proj:
            layer.weight = arr(weight)
        else:
            # The fourth head stays random. Random spare K channels let
            # zero Q channels learn. Spare V channels feed zero outputs.
            start = 3 * width // 4
            raw = arr(weight)
            if layer is a.value_proj or layer is a.key_proj:
                active = mx.arange(width) % (width // 4) < WIDTH // 4
                raw = mx.where(active[:, None], raw, layer.weight)
            layer.weight = mx.concatenate([raw[:start], layer.weight[start:]])
    # The extra channels and blocks start with random inputs and zero
    # output projections so that they can begin learning on the first update.
    for i, block in enumerate(blocks):
        if i:
            block.attention.out_proj.weight = mx.zeros_like(
                block.attention.out_proj.weight
            )
        block.linear2.bias = mx.zeros_like(block.linear2.bias)
        if i >= 6:
            block.linear2.weight = mx.zeros_like(block.linear2.weight)
            continue
        sl = slice(i * UNITS, (i + 1) * UNITS)
        first = block.linear1
        first.weight = mx.concatenate([arr(wide["w1"][sl]), first.weight[UNITS:]])
        first.bias = mx.concatenate([arr(wide["b1"][sl]), first.bias[UNITS:]])
        block.linear2.weight = mx.concatenate(
            [arr(wide["w2"][:, sl]), mx.zeros((width, 4 * width - UNITS))], axis=1
        )
