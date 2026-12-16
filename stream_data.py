"""One pass over unique code windows, file splits and a project transfer test."""

import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

SOURCES = (
    (
        "sqlite/sqlite",
        "version-3.46.1",
        "99c578c9326b12374a64dedae88a63d17557b5d2b0ac65122be67cb3fa2703da",
        "src/",
        ".c",
    ),
    (
        "protocolbuffers/protobuf",
        "v28.3",
        "7c3ebd7aaedd86fa5dc479a0fda803f602caaf78d8aff7ce83b89e1b8ae7442a",
        "src/google/protobuf/",
        ".cc",
    ),
    (
        "facebook/zstd",
        "v1.5.6",
        "30f35f71c1203369dc979ecde0400ffea93c27391bfd2ac5a9715d2173d92ff7",
        "lib/",
        ".c",
    ),
    (
        "ocornut/imgui",
        "v1.91.5",
        "2aa2d169c569368439e5d5667e0796d09ca5cc6432965ce082e516937d7db254",
        "",
        ".cpp",
    ),
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def archive_files(root, source, download):
    project, tag, digest, prefix, extension = source
    path = Path(root) / (project + ".tar.gz")
    if not path.exists():
        if not download:
            raise FileNotFoundError("Pass --download to retrieve public archives")
        with urllib.request.urlopen(
            f"https://codeload.github.com/{project}/tar.gz/refs/tags/{tag}", timeout=90
        ) as r:
            raw = r.read(32 * 1024**2)
        if sha(raw) != digest:
            raise ValueError(f"Unexpected download for {project}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if sha(path.read_bytes()) != digest:
        raise ValueError("Archive hash mismatch")
    with tarfile.open(path, "r:gz") as a:
        for member in a:
            if not member.isfile() or not member.name.endswith(extension):
                continue
            name = member.name.split("/", 1)[1]
            if (
                not name.startswith(prefix)
                or "third_party" in name
                or "examples/" in name
                or ".pb.cc" in name
            ):
                continue
            yield name, a.extractfile(member).read()


def stream(root, download=False):
    sizes = {"train": 8192, "valid": 256, "test": 512, "transfer": 512}
    return collect(root, download, SOURCES, sizes)


def collect(root, download, sources, sizes, exclude=()):
    output = {k: [] for k in sizes}
    seen = set(exclude)
    files = {}
    for i, source in enumerate(sources):
        pools = {k: [] for k in sizes}
        for name, data in archive_files(root, source, download):
            slot = int(sha(name.encode())[:8], 16) % 10
            part = (
                ("valid" if slot == 0 else "test" if slot == 1 else "train")
                if i < 2
                else "transfer"
            )
            for j in range(0, len(data) - 128, 129):
                row = data[j : j + 129]
                if row not in seen:
                    seen.add(row)
                    pools[part].append((name, row))
        for k in ("train", "valid", "test") if i < 2 else ("transfer",):
            pool = pools[k]
            if len(pool) < sizes[k]:
                raise ValueError(f"Insufficient {source[0]} {k} windows ({len(pool)})")
            ids = np.random.default_rng(81451 + i).choice(
                len(pool), sizes[k], replace=False
            )
            output[k].extend(pool[j][1] for j in ids)
            names = sorted({pool[j][0] for j in ids})
            files[source[0] + "/" + k] = dict(
                count=len(names), names_sha256=sha("\n".join(names).encode())
            )
    arrays = {
        k: np.frombuffer(b"".join(v), np.uint8).reshape(-1, 129)
        for k, v in output.items()
    }
    return arrays, files
