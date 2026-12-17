"""A lossless, train-only code vocabulary with byte fallback and fixed windows."""

import hashlib
import re
from collections import Counter

PIECE = re.compile(
    rb"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|[ \t]+|\r\n|::|->|==|!=|<=|>=|\+\+|--|&&|\|\||<<|>>|.",
    re.S,
)
IGNORE = -100


def dictionary(windows, limit=4096):
    counts = Counter()
    for window in windows:
        counts.update(w for w in PIECE.findall(bytes(window)[1:]) if len(w) > 1)
    entries = sorted(counts, key=lambda w: (-counts[w], w))[: limit - 256]
    if len(entries) != limit - 256:
        raise ValueError("Insufficient vocabulary")
    return {word: 256 + i for i, word in enumerate(entries)}


def digest(words):
    h = hashlib.sha256()
    for key, v in sorted(words.items(), key=lambda x: x[1]):
        h.update(v.to_bytes(2, "big") + len(key).to_bytes(2, "big") + key)
    return h.hexdigest()


def encode(window, words):
    raw = bytes(window)
    if len(raw) != 129:
        raise ValueError("Expected a complete byte window")
    row = [raw[0]]
    for piece in PIECE.findall(raw[1:]):
        if piece in words:
            row.append(words[piece])
        else:
            row.extend(piece)
    return row + [IGNORE] * (129 - len(row))
