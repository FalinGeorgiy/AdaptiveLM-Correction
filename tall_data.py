"""Deterministic C/C++ token splits for the long-horizon runs."""

import hashlib
import sys
import tarfile
import time
import urllib.request
from array import array
from collections import Counter

from code_lexicon import PIECE, digest

SOURCES = (
    (
        "FFmpeg/FFmpeg",
        "n7.1",
        "c",
        "7ddad2d992bd250a6c56053c26029f7e728bebf0f37f80cf3f8a0e6ec706431a",
    ),
    (
        "postgres/postgres",
        "REL_17_0",
        "c",
        "9a4b01944f9749e90e28b58e3c8556d900b68e3eef02ee509284d5312831787d",
    ),
    (
        "godotengine/godot",
        "4.3-stable",
        "cpp",
        "6a441d02957432d76343052296dc514b1b6bd72af920c9f2518b1ec3cb534874",
    ),
    (
        "blender/blender",
        "v4.2.0",
        "cpp",
        "2a38e19051b9a889f232f8fcd99ea5f253412a2e31a783227243bc54f1544f04",
    ),
    (
        "opencv/opencv",
        "4.10.0",
        "cpp",
        "b2171af5be6b26f7a06b1229948bbb2bdaa74fcf5cd097e0af6378fce50a6eb9",
    ),
    (
        "php/php-src",
        "php-8.3.12",
        "c",
        "d5d4e6ffc6d6b2f02a87c45741623e08045ec6509ade44a1033e0f8bbb374119",
    ),
)
SKIP = set(
    "vendor deps external third-party third_party contrib bundled thirdparty 3rdparty extern tests test examples samples extra doc docs libextern datafiles".split()
)
N_TRAIN = 786432
N_DEV = 1024
WINDOW = 129


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**19), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(root, source, download=False):
    project, tag, _, expected = source
    path = root / (project.split("/")[1] + ".tgz")
    if not path.exists():
        if not download:
            raise FileNotFoundError(project)
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                url = f"https://codeload.github.com/{project}/tar.gz/refs/tags/{tag}"
                with urllib.request.urlopen(url, timeout=60) as r, path.open("wb") as f:
                    for part in iter(lambda: r.read(2**19), b""):
                        f.write(part)
                        if f.tell() > 145_000_000:
                            raise ValueError("Archive size")
                if sha(path) != expected:
                    raise ValueError("Download digest")
                break
            except OSError:
                path.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if sha(path) != expected:
        raise ValueError("Archive digest")
    return path


def records(path, source, train_only=False):
    project, _, lang, _ = source
    ext = (".c",) if lang == "c" else (".cpp", ".cc", ".cxx")
    with tarfile.open(path, "r|gz", bufsize=262144) as archive:
        for item in archive:
            if not (
                item.isfile()
                and item.name.endswith(ext)
                and 256 <= item.size <= 2_000_000
            ):
                continue
            name = item.name.split("/", 1)[1]
            if set(name.lower().split("/")) & SKIP:
                continue
            part = (
                int.from_bytes(
                    hashlib.sha256((project + "/" + name).encode()).digest()[:4], "big"
                )
                % 20
            )
            if part == 0 or (part == 1 and train_only):
                continue
            raw = archive.extractfile(item).read()
            if (
                b"\x00" in raw
                or b"generated automatically" in raw[:1024].lower()
                or b"do not edit" in raw[:1024].lower()
            ):
                continue
            yield part == 1, raw


def lexicon(archives):
    c = Counter()
    for path, source in archives:
        left = 524288
        for _, raw in records(path, source, True):
            c.update(x for x in PIECE.findall(raw[:left]) if len(x) > 1)
            left -= len(raw)
            if left <= 0:
                break
        if left > 0:
            raise ValueError("Small vocabulary source")
    keys = sorted(c, key=lambda x: (-c[x], x))[:3840]
    if len(keys) != 3840:
        raise ValueError("Short lexicon")
    return {piece: 256 + i for i, piece in enumerate(keys)}


def encode_file(raw, vocab):
    tok = array("H")
    extend = tok.extend
    append = tok.append
    get = vocab.get
    for piece in PIECE.findall(raw):
        idx = get(piece)
        if idx is None:
            extend(piece)
        else:
            append(idx)
    if sys.byteorder != "little":
        tok.byteswap()
    return tok.tobytes()


def windows(content):
    width = WINDOW * 2
    for i in range(0, len(content) - width + 1, width):
        yield content[i : i + width]


def inputs(root, download=False):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(lambda s: fetch(root, s, download), SOURCES))
    archives = list(zip(paths, SOURCES, strict=True))
    vocab = lexicon(archives)
    lengths = np.ones(4096, dtype=np.int32)
    for word, idx in vocab.items():
        lengths[idx] = len(word)
    pools = {(lang, dev): [] for lang in ("c", "cpp") for dev in (False, True)}
    seen = set()
    rejected = 0
    for i, (path, source) in enumerate(archives):
        for dev, raw in records(path, source):
            dest = pools[(source[2], dev)]
            for row in windows(encode_file(raw, vocab)):
                key = hashlib.sha256(row[2:]).digest()
                if key in seen:
                    rejected += 1
                else:
                    seen.add(key)
                    dest.append((i, row))
    rng = np.random.default_rng(945817)

    def pick(lang, dev):
        pool = pools[(lang, dev)]
        n = (N_DEV if dev else N_TRAIN) // 2
        if len(pool) < n:
            raise ValueError(f"Too few rows: {lang}, {dev}, {len(pool)}")
        return [pool[i] for i in rng.choice(len(pool), n, replace=False)]

    def combine(dev):
        a, b = pick("c", dev), pick("cpp", dev)
        records = [
            item for i in range(0, len(a), 32) for item in a[i : i + 32] + b[i : i + 32]
        ]
        counts = Counter(i for i, _ in records)
        data = np.frombuffer(b"".join(raw for _, raw in records), dtype="<u2").reshape(
            -1, WINDOW
        )
        return data, [counts[i] for i in range(len(SOURCES))]

    train, train_parts = combine(False)
    val, val_parts = combine(True)
    sizes = [len(v) for v in pools.values()]
    byte_count = sum(
        int(lengths[group[:, 1:]].sum()) for group in np.array_split(train, 128)
    )
    dev_bytes = int(lengths[val[:, 1:]].sum())
    return (
        train,
        val,
        [
            digest(vocab),
            hashlib.sha256(train).hexdigest(),
            hashlib.sha256(val).hexdigest(),
            byte_count,
            dev_bytes,
            train_parts,
            val_parts,
            sizes,
            rejected,
        ],
    )
