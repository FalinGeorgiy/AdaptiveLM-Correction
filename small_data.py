"""Recreate the balanced expanded50 training and development streams from public releases."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import auto_data
import capacity_data
import depth_data
import stream_data
from stream_data import archive_files, sha

EXPECTED = {
    "train": "23289a74d865d65d34959dfce68cac6389fc9e7d124ed8d17a1548a91f19b119",
    "signal": "35403f0b085536b45752a0e691b6a40d82cd873acefebdb2f81ce5d247695de8",
}
SOURCES = (
    stream_data.SOURCES[:2]
    + depth_data.SOURCES
    + auto_data.SOURCES
    + capacity_data.SOURCES
)
IGNORE = (
    "/vendor/",
    "/deps/",
    "/external/",
    "/third-party/",
    "/contrib/",
    "/bundled/",
    "/thirdparty/",
)


def previous(root):
    # Reconstruct the prior exclusion sets, including the two transfer sources.
    trained, held = set(), set()
    for data in (
        stream_data.stream(root)[0],
        depth_data.larger(root)[0],
        auto_data.corpus(root)[0],
        capacity_data.data(root)[0],
    ):
        for key, rows in data.items():
            (trained if key == "train" else held).update(map(bytes, rows))
    return trained, held


def pools(root):
    trained, held = previous(root)
    seen = set()
    for index, src in enumerate(SOURCES):
        train, fresh = [], []
        for path, body in archive_files(root, src, False):
            if any(k in ("/" + path).lower() for k in IGNORE):
                continue
            reserved = int(sha(path.encode())[:8], 16) % 10 < (2 if index < 4 else 3)
            rows = [body[j : j + 129] for j in range(0, len(body) - 128, 129)]
            if held.intersection(rows) or (reserved and trained.intersection(rows)):
                continue
            keep = []
            for row in rows:
                if row not in seen:
                    seen.add(row)
                    keep.append(row)
            if reserved and keep:
                fresh.append(keep)
            if not reserved:
                train.extend(keep)
        yield train, fresh


def select(groups):
    rng = np.random.default_rng(782941)
    parts = {k: [[], []] for k in EXPECTED}
    for lang in (0, 1):
        fresh = []
        for quota, (train, files) in zip(
            (34816, 26624, 51200, 83968), groups[lang::2], strict=True
        ):
            ids = rng.choice(len(train), quota, replace=False)
            parts["train"][lang].extend(train[i] for i in ids)
            fresh.extend(files)
        rng.shuffle(fresh)
        # Preserve the original RNG sequence while discarding held-out indices.
        sizes = dict(test=1024, watch=256, signal=128)
        left = sizes.copy()
        for rows in fresh:
            split = max(sizes, key=lambda k: left[k] / sizes[k])
            n = min(left[split], len(rows))
            if n:
                ids = rng.choice(len(rows), n, replace=False)
                if split == "signal":
                    parts[split][lang].extend(rows[i] for i in ids)
                left[split] -= n
    result = {}
    for key, (c, cpp) in parts.items():
        rng.shuffle(c)
        rng.shuffle(cpp)
        ordered = []
        for i in range(0, len(c), 4):
            batch = c[i : i + 4] + cpp[i : i + 4]
            rng.shuffle(batch)
            ordered.extend(batch)
        raw = b"".join(ordered)
        if sha(raw) != EXPECTED[key]:
            raise ValueError(f"Incorrect {key} digest")
        result[key] = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 129)
    return result


def inputs(root, download=False):
    root = Path(root)
    if download:

        def fetch(src):
            next(archive_files(root, src, True))

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, SOURCES + stream_data.SOURCES[2:]))
    return select(list(pools(root)))
