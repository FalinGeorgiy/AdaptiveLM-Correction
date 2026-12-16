"""Larger public split or non-overlapping rows from local files."""

import numpy as np

from stream_data import collect, stream

SOURCES = (
    (
        "curl/curl",
        "curl-8_11_1",
        "78baef817c33a0a11b990d031a706dc1486f614b581e22949fc101add32c4cc8",
        "lib/",
        ".c",
    ),
    (
        "abseil/abseil-cpp",
        "20240722.0",
        "f50e5ac311a81382da7fa75b97310e4b9006474f9560ac46f54a9967f07d4ae3",
        "absl/",
        ".cc",
    ),
)


def larger(root, download=False):
    first, _ = stream(root, download)
    exclude = {bytes(r) for a in first.values() for r in a}
    return collect(
        root, download, SOURCES, dict(train=16384, valid=256, test=512), exclude
    )


def local_rows(files):
    """Deduplicate rows, keep file boundaries and only use whole batches."""
    seen = set()
    used = set()
    result = {}
    for part in ("train", "valid", "test"):
        rows = []
        for path in files[part]:
            stat = path.stat()
            key = stat.st_dev, stat.st_ino
            if key in used:
                raise ValueError("Provide separate input files")
            used.add(key)
            buf = path.read_bytes()
            for i in range(0, len(buf) - 128, 129):
                row = buf[i : i + 129]
                if row not in seen:
                    seen.add(row)
                    rows.append(row)
        if part == "train":
            rows = rows[: len(rows) // 8 * 8]
            if len(rows) < 8 * 129:
                raise ValueError("Need at least 1,032 unique training windows")
        if not rows:
            raise ValueError(f"No usable rows in {part}")
        result[part] = np.frombuffer(b"".join(rows), np.uint8).reshape(-1, 129)
    return result
