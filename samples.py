"""Balanced unique byte windows. Matches the two earlier Adaptive LM splits."""

import tarfile

import numpy as np

from byte_data import make_bytes
from corpus import ARCHIVES


def datasets(data):
    d = make_bytes(data)
    d["train"] = np.concatenate([x[:128] for x in np.split(d["train"], 2)])
    if len(set(map(bytes, np.concatenate(list(d.values()))))) != sum(
        map(len, d.values())
    ):
        raise ValueError("Duplicate windows")
    return d


def new_test(source, d):
    seen = set(map(bytes, np.concatenate(list(d.values()))))
    halves = []
    for lang, fname in [("lua", "lvm.c"), ("fmt", "os-test.cc")]:
        with tarfile.open(source / (lang + ".tar.gz"), "r:gz") as archive:
            data = archive.extractfile(ARCHIVES[lang][2] + fname).read()
        rows = []
        for i in range(0, len(data) - 128, 129):
            row = data[i : i + 129]
            if row not in seen:
                seen.add(row)
                rows.append(row)
        order = np.random.default_rng(882).choice(len(rows), 64, replace=False)
        halves.append(
            np.frombuffer(b"".join(rows[i] for i in order), np.uint8).reshape(64, 129)
        )
    return np.concatenate(halves)


FILES = {
    "train": dict(lua=["lparser.c", "lcode.c"], fmt=["std-test.cc", "xchar-test.cc"]),
    "valid": dict(lua=["lapi.c"], fmt=["format-impl-test.cc"]),
    "test": dict(lua=["ldo.c"], fmt=["module-test.cc"]),
}


def transfer_data(data):
    previous = datasets(data)
    previous["extra"] = new_test(data, previous)
    seen = set(map(bytes, np.concatenate(list(previous.values()))))
    result = {}
    for part, size in [("train", 128), ("valid", 48), ("test", 64)]:
        halves = []
        for lang in ["lua", "fmt"]:
            bins = []
            with tarfile.open(data / (lang + ".tar.gz"), "r:gz") as archive:
                for fname in FILES[part][lang]:
                    buf = archive.extractfile(ARCHIVES[lang][2] + fname).read()
                    for i in range(0, len(buf) - 128, 129):
                        row = buf[i : i + 129]
                        if row not in seen:
                            seen.add(row)
                            bins.append(row)
            order = np.random.default_rng(4130).choice(len(bins), size, replace=False)
            halves.append(
                np.frombuffer(b"".join(bins[i] for i in order), np.uint8).reshape(
                    size, 129
                )
            )
        result[part] = np.concatenate(halves)
    return result
