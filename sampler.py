"""Subsample whole byte windows with equal inclusion probabilities. NumPy only."""

import numpy as np


def features(windows):
    """Count input bytes and 256 hashed adjacent-byte pairs, excluding the last target."""
    if windows.ndim != 2 or windows.dtype != np.uint8 or windows.shape[1] < 3:
        raise ValueError("Expected uint8 rows with at least two inputs and one target")
    x = windows[:, :-1].astype(np.int32)
    pairs = (131 * x[:, :-1] + x[:, 1:]) % 256
    bins = np.concatenate((x, 256 + pairs), axis=1)
    offsets = 512 * np.arange(len(x), dtype=np.int64)[:, None]
    counts = np.bincount((bins + offsets).ravel(), minlength=512 * len(x))
    return counts.reshape(len(x), 512).astype(np.float64)


def partition(windows, rng, candidates=16):
    """Pick four equal groups before drawing which one to omit.

    A single candidate is an ordinary uniform partition with no scoring cost.
    """
    n = len(windows)
    if not n or n % 4 or not isinstance(candidates, int) or candidates < 1:
        raise ValueError(
            "Use a positive multiple of four rows and at least one candidate"
        )
    if windows.ndim != 2 or windows.dtype != np.uint8 or windows.shape[1] < 3:
        raise ValueError("Expected uint8 byte windows")
    if candidates == 1:
        return rng.permutation(n).reshape(4, -1)

    groups = rng.permuted(np.broadcast_to(np.arange(n), (candidates, n)), axis=1)
    groups = groups.reshape(candidates, 4, n // 4)
    x = features(windows)
    x -= x.mean(axis=0)
    # Summing within-group inner products gives the squared norm of each
    # group's feature sum. The Gram matrix avoids copying features per candidate.
    gram = np.einsum("if,jf->ij", x, x)
    scores = gram[groups[..., :, None], groups[..., None, :]].sum(axis=(1, 2, 3))
    return groups[scores.argmin()]


def sample_indices(windows, rng, candidates=16):
    """Keep 3/4 of a batch, preserving order and all tokens within a kept row."""
    groups = partition(windows, rng, candidates)
    keep = np.ones(len(windows), dtype=bool)
    keep[groups[rng.integers(4)]] = False
    return np.flatnonzero(keep)
