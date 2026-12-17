"""Balanced one-pass C and C++ windows with four disjoint file partitions."""

import numpy as np

from auto_plan import BATCH, STEPS
from stream_data import archive_files, sha

SOURCES = (
    (
        "git/git",
        "v2.47.1",
        "30654cc6c0142fa68050cc7b0ee6a2a65944288b907821781112efaf24293b23",
        "",
        ".c",
    ),
    (
        "facebook/rocksdb",
        "v9.7.3",
        "acfabb989cbfb5b5c4d23214819b059638193ec33dad2d88373c46448d16d38b",
        "",
        ".cc",
    ),
)
SIZES = dict(train=STEPS * BATCH // 2, signal=128, watch=256, test=1024)


def corpus(root, download=False):
    selected = {k: [] for k in SIZES}
    files = {}
    seen = set()
    for i, source in enumerate(SOURCES):
        pools = {k: [] for k in SIZES}
        for path, body in archive_files(root, source, download):
            if any(
                k in ("/" + path).lower()
                for k in (
                    "/vendor/",
                    "/deps/",
                    "/external/",
                    "/third-party/",
                    "/contrib/",
                    "/bundled/",
                    "/thirdparty/",
                )
            ):
                continue
            slot = int(sha(path.encode())[:8], 16) % 10
            part = ("signal", "watch", "test")[slot] if slot < 3 else "train"
            for j in range(0, len(body) - 128, 129):
                row = body[j : j + 129]
                if row not in seen:
                    seen.add(row)
                    pools[part].append((path, row))
        for k, size in SIZES.items():
            idx = np.random.default_rng(34970 + 10 * i + list(SIZES).index(k)).choice(
                len(pools[k]), size, replace=False
            )
            selected[k].extend(pools[k][j][1] for j in idx)
            names = sorted({pools[k][j][0] for j in idx})
            files[source[0] + "/" + k] = dict(
                count=len(names), names_sha256=sha("\n".join(names).encode())
            )
    arrays = {
        k: np.frombuffer(b"".join(v), np.uint8).reshape(-1, 129)
        for k, v in selected.items()
    }
    return arrays, files


def inputs(root, download, seed):
    arrays, files = corpus(root, download)
    rows = arrays["train"]
    arrays["train"] = rows[np.random.default_rng(seed).permutation(len(rows))]
    hashes = {k: sha(v.tobytes()) for k, v in arrays.items()}
    return arrays, dict(files=files, hashes=hashes)
