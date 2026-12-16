"""One independent code split from zlib and GoogleTest, using disjoint files."""

import hashlib
import tarfile
import urllib.request

import numpy as np

PROJECTS = (
    (
        "https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.3.1",
        "17e88863f3600672ab49182f217281b6fc4d3c762bde361935e436a95214d05c",
        "zlib-1.3.1/",
        ("deflate.c", "trees.c", "inflate.c"),
    ),
    (
        "https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.15.2",
        "7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926",
        "googletest-1.15.2/googletest/src/",
        ("gtest.cc", "gtest-port.cc", "gtest-printers.cc"),
    ),
)


def independent(root, previous, download=False):
    """Deduplicate against both earlier splits before sampling balanced rows."""
    seen = {bytes(row) for d in previous.values() for arr in d.values() for row in arr}
    parts = {"train": 128, "valid": 48, "test": 64}
    rows = {name: [] for name in parts}
    for url, sha, prefix, files in PROJECTS:
        path = root / (prefix.split("/")[0] + ".tar.gz")
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    "Pass --download to fetch the two study archives"
                )
            with urllib.request.urlopen(url, timeout=60) as response:
                blob = response.read(8000000)
            if hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError(f"Unexpected data at {url}")
            path.write_bytes(blob)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Archive checksum mismatch")
        with tarfile.open(path, "r:gz") as archive:
            for (name, size), filename in zip(parts.items(), files, strict=True):
                buf = archive.extractfile(prefix + filename).read()
                unique = []
                for i in range(0, len(buf) - 128, 129):
                    row = buf[i : i + 129]
                    if row not in seen:
                        seen.add(row)
                        unique.append(row)
                indices = np.random.default_rng(4130).choice(
                    len(unique), size, replace=False
                )
                rows[name].extend(unique[i] for i in indices)
    return {
        k: np.frombuffer(b"".join(v), np.uint8).reshape(-1, 129)
        for k, v in rows.items()
    }
