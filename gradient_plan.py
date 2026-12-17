"""Frozen gradient-coherence experiment. No validation feedback to the controller."""

import math

SEEDS = (245477, 459677, 663263)
# width, depth, batch, steps, selected depth, peak LR, BPB checkpoint, accuracy
SIZES = {
    "pilot": (96, 12, 32, 8192, 4, 0.003, 1.80, 0.65),
    "code": (1408, 12, 8, 3072, 2, 0.0003, 2.55, 0.38),
    "billion": (2048, 20, 8, 2048, 2, 0.0003, 2.55, 0.38),
}
PERIOD = 256
PULSE = 16
FINISH = 128
DROP = 0.02


def fixed(size):
    return ("1", "2", "3", "4", "5", "6", "10", str(SIZES[size][1]))


def order(size, seed):
    full = fixed(size)[-1]
    a = ("4", "grad", "2", "6", full, "prefix", "1", "5", "3", "10")
    b = ("prefix", "10", "3", "1", "grad", "5", "4", full, "6", "2")
    return (a, a[::-1], b)[SEEDS.index(seed)]


def param_count(size, d):
    w = SIZES[size][0]
    v = 256 if size == "pilot" else 4096
    return (2 * v + 130) * w + d * (12 * w * w + 9 * w)


def select(scores, k):
    if not 1 <= k <= len(scores) or any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("Invalid gradient statistics")
    # Keep the first block. Return the winning blocks in network order.
    return (
        0,
        *sorted(sorted(range(1, len(scores)), key=lambda i: (-scores[i], i))[: k - 1]),
    )


def segments(size, arm, start, choice):
    """Routes following a full pulse. Endpoints are exclusive."""
    _, depth, _, steps, k, *_ = SIZES[size]
    if start % PERIOD or not 0 <= start < steps:
        raise ValueError("Invalid period")
    full = tuple(range(depth))
    end = start + PERIOD
    if arm in fixed(size):
        return [(start, end, tuple(range(int(arm))))]
    if arm not in ("grad", "prefix"):
        raise ValueError(arm)
    sparse = tuple(range(k)) if arm == "prefix" else choice
    if (
        len(sparse) != k
        or sparse[0] != 0
        or sparse[-1] >= depth
        or tuple(sorted(set(sparse))) != sparse
    ):
        raise ValueError("Invalid active set")
    stop = min(end, steps - FINISH)
    return [(start, start + PULSE, full), (start + PULSE, stop, sparse)] + (
        [(stop, end, full)] if stop < end else []
    )


def target(size, bpb, acc):
    return bpb <= SIZES[size][-2] and acc >= SIZES[size][-1]
