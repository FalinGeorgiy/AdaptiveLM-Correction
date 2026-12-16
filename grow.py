"""Grow a trained pre-norm Transformer without changing its next-byte function."""

import mlx.core as mx

from model import LM


def blocks(model):
    return [*model.prefix.layers, *model.tail.layers]


def expand(small: LM, large: LM):
    """Populate an independently initialized larger LM with the compact predictor."""
    width = small.prefix.token.weight.shape[-1]
    target = large.prefix.token.weight.shape[-1]
    left, right = blocks(small), blocks(large)
    if (
        target <= width
        or target % width
        or len(left) > len(right)
        or small.prefix.pos.weight.shape[0] != large.prefix.pos.weight.shape[0]
    ):
        raise ValueError(
            "Growth needs matching context, a multiple of the width and at least as many blocks"
        )
    scale = target // width

    def read(w):
        return mx.tile(w, (1, scale)) / scale

    def repeat_norm(a, b):
        b.weight = mx.tile(a.weight, (scale,))
        b.bias = mx.tile(a.bias, (scale,))

    for name in ("token", "pos"):
        getattr(large.prefix, name).weight = mx.tile(
            getattr(small.prefix, name).weight, (1, scale)
        )
    repeat_norm(small.tail.ln, large.tail.ln)
    large.tail.head.weight = read(small.tail.head.weight)

    # Per head, only the original channels affect scores and values at the
    # handoff. Random spare K and V rows let Q and the output begin learning.
    head = width // 4
    for old, new in zip(left, right[: len(left)], strict=True):
        repeat_norm(old.ln1, new.ln1)
        repeat_norm(old.ln2, new.ln2)
        a, b = old.attention, new.attention
        for name in ("query_proj", "key_proj", "value_proj"):
            layer = getattr(b, name)
            rows = read(getattr(a, name).weight).reshape(4, head, target)
            if name != "value_proj":
                rows = rows * (scale**0.25)
            extra = layer.weight.reshape(4, target // 4, target)[:, head:]
            if name == "query_proj":
                extra = mx.zeros_like(extra)
            layer.weight = mx.concatenate((rows, extra), axis=1).reshape(target, target)
        out = a.out_proj.weight.reshape(width, 4, head)
        padded = mx.pad(out, [(0, 0), (0, 0), (0, target // 4 - head)])
        b.out_proj.weight = mx.tile(padded.reshape(width, target), (scale, 1))
        n = 4 * width
        new.linear1.weight = mx.concatenate(
            (read(old.linear1.weight), new.linear1.weight[n:])
        )
        new.linear1.bias = mx.concatenate((old.linear1.bias, new.linear1.bias[n:]))
        new.linear2.weight = mx.tile(
            mx.pad(old.linear2.weight, [(0, 0), (0, 4 * target - n)]), (scale, 1)
        )
        new.linear2.bias = mx.tile(old.linear2.bias, (scale,))
    for layer in right[len(left) :]:
        layer.attention.out_proj.weight = mx.zeros_like(layer.attention.out_proj.weight)
        layer.linear2.weight = mx.zeros_like(layer.linear2.weight)
        layer.linear2.bias = mx.zeros_like(layer.linear2.bias)
