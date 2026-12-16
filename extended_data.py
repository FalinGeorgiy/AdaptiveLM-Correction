"""Replace only the D test files. Exclude windows from every previous split."""

import hashlib
import tarfile

import numpy as np

from generalization import PROJECTS, independent
from horizon_data import split_d

TEST_FILES = (
    ("contrib/minizip/miniunz.c", "contrib/minizip/minizip.c"),
    (
        "googletest/test/googletest-port-test.cc",
        "googletest/test/googletest-filepath-test.cc",
    ),
)


def split_e(root, previous, download=False):
    d = split_d(root, previous, download)
    c = independent(root, previous)
    seen = {
        bytes(r) for ds in [*previous.values(), c, d] for a in ds.values() for r in a
    }
    return replace_test(root, d, seen, TEST_FILES)


def split_f(root, previous, download=False):
    e = split_e(root, previous, download)
    d = split_d(root, previous)
    c = independent(root, previous)
    seen = {
        bytes(r) for ds in [*previous.values(), c, d, e] for a in ds.values() for r in a
    }
    return replace_test(
        root,
        d,
        seen,
        (
            ("contrib/puff/puff.c", "crc32.c"),
            (
                "googletest/test/googletest-param-test-test.cc",
                "googletest/test/googletest-output-test_.cc",
            ),
        ),
    )


def replace_test(root, d, seen, test_files):
    rows = []
    for files, (_, sha, prefix, _) in zip(test_files, PROJECTS, strict=True):
        folder = prefix.split("/")[0]
        path = root / (folder + ".tar.gz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Wrong archive")
        with tarfile.open(path, "r:gz") as archive:
            for name in files:
                data = archive.extractfile(folder + "/" + name).read()
                pool = []
                for i in range(0, len(data) - 128, 129):
                    row = data[i : i + 129]
                    if row not in seen:
                        seen.add(row)
                        pool.append(row)
                indices = np.random.default_rng(53503).choice(
                    len(pool), 64, replace=False
                )
                rows.extend(pool[i] for i in indices)
    return dict(d, test=np.frombuffer(b"".join(rows), np.uint8).reshape(256, 129))
