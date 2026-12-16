"""Disjoint train, validation and test files. Deduplicate complete byte windows."""

import numpy as np

from corpus import FILES


def make_bytes(source):
    seen = set()
    out = {}
    for part, size in [("train", 512), ("valid", 48), ("test", 64)]:
        halves = []
        for lang in ["lua", "fmt"]:
            candidates = []
            for name in FILES[lang][part]:
                data = (source / part / lang / name).read_bytes()
                for j in range(0, len(data) - 128, 129):
                    buf = data[j : j + 129]
                    if buf not in seen:
                        seen.add(buf)
                        candidates.append(buf)
            if size > len(candidates):
                raise ValueError("Insufficient unique windows")
            idx = np.random.default_rng(952).choice(
                len(candidates), size, replace=False
            )
            halves.append(
                np.frombuffer(b"".join(candidates[i] for i in idx), np.uint8).reshape(
                    -1, 129
                )
            )
        # Two contiguous halves each contain both even and odd examples.
        out[part] = np.concatenate(halves)
    return out
