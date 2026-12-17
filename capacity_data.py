"""Fresh CPython and Arrow code windows for the small-model diagnostic."""

import numpy as np

from capacity_plan import BATCH, STEPS
from stream_data import archive_files, sha

SOURCES = (
    (
        "python/cpython",
        "v3.12.6",
        "657cf5f03430e308212c072281c26112dec29748eb461e358852252c5d000d02",
        "",
        ".c",
    ),
    (
        "apache/arrow",
        "apache-arrow-18.1.0",
        "026ecabd74f7b075f6c74e5448132ba40f35688a29d07616bcc1bd976676706c",
        "cpp/",
        ".cc",
    ),
)
SIZES = dict(tune=256, watch=256, test=1024, train=STEPS * BATCH // 2)


def data(root, download=False):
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
            part = ("tune", "watch", "test")[slot] if slot < 3 else "train"
            for j in range(0, len(body) - 128, 129):
                row = body[j : j + 129]
                if row not in seen:
                    seen.add(row)
                    pools[part].append((path, row))
        for j, (k, size) in enumerate(SIZES.items()):
            idx = np.random.default_rng(41119 + 10 * i + j).choice(
                len(pools[k]), size, replace=False
            )
            selected[k].extend(pools[k][q][1] for q in idx)
            names = sorted({pools[k][q][0] for q in idx})
            files[source[0] + "/" + k] = dict(
                count=len(names), names_sha256=sha("\n".join(names).encode())
            )
    arrays = {
        k: np.frombuffer(b"".join(v), np.uint8).reshape(-1, 129)
        for k, v in selected.items()
    }
    return arrays, dict(
        files=files, hashes={k: sha(v.tobytes()) for k, v in arrays.items()}
    )


def permute(rows, seed):
    return rows[np.random.default_rng(seed).permutation(len(rows))]
