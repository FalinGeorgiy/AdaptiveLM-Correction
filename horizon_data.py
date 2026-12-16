"""A larger balanced split D on distinct files of the C projects."""

import hashlib
import tarfile

import numpy as np

from generalization import PROJECTS, independent

FILES = (
    (
        ("contrib/minizip/zip.c", "contrib/minizip/unzip.c", "gzlib.c"),
        ("gzread.c",),
        ("gzwrite.c",),
    ),
    (
        ("googletest/test/gtest_unittest.cc",),
        ("googletest/test/googletest-death-test-test.cc",),
        ("googletest/test/googletest-printers-test.cc",),
    ),
)


def split_d(data, previous, download=False):
    c = independent(data, previous, download)
    seen = {bytes(x) for d in [*previous.values(), c] for a in d.values() for x in a}
    rows = dict(train=[], valid=[], test=[])
    for files, (_, sha, prefix, _) in zip(FILES, PROJECTS, strict=True):
        folder = prefix.split("/")[0]
        path = data / (folder + ".tar.gz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Wrong archive")
        with tarfile.open(path, "r:gz") as archive:
            for part, names, n in zip(rows, files, (512, 48, 64), strict=True):
                pool = []
                for name in names:
                    src = archive.extractfile(folder + "/" + name).read()
                    for i in range(0, len(src) - 128, 129):
                        row = src[i : i + 129]
                        if row not in seen:
                            seen.add(row)
                            pool.append(row)
                indices = np.random.default_rng(85201).choice(
                    len(pool), n, replace=False
                )
                rows[part].extend(pool[i] for i in indices)
    return {
        k: np.frombuffer(b"".join(v), np.uint8).reshape(-1, 129)
        for k, v in rows.items()
    }
