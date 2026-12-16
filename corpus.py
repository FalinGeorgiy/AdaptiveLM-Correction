"""Reproduce the corpus from two public source archives. Only selected text files are read."""

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

ARCHIVES = {
    "lua": (
        "https://www.lua.org/ftp/lua-5.4.7.tar.gz",
        "9fbf5e28ef86c69858f6d3d34eccc32e911c1a28b4120ff3e84aaa70cfbf1e30",
        "lua-5.4.7/src/",
    ),
    "fmt": (
        "https://codeload.github.com/fmtlib/fmt/tar.gz/refs/tags/11.1.4",
        "ac366b7b4c2e9f0dde63a59b3feb5ee59b67974b14ee5dc9ea8ad78aa2c1ee1e",
        "fmt-11.1.4/test/",
    ),
}
FILES = {
    "lua": {
        "train": ["lstrlib.c", "lmathlib.c", "lbaselib.c", "lauxlib.c"],
        "valid": ["ltablib.c"],
        "test": ["lutf8lib.c", "liolib.c"],
    },
    "fmt": {
        "train": ["format-test.cc", "base-test.cc", "ranges-test.cc"],
        "valid": ["compile-test.cc"],
        "test": ["chrono-test.cc", "printf-test.cc"],
    },
}


def prepare(root, download=False):
    for name, (url, checksum, prefix) in ARCHIVES.items():
        path = root / (name + ".tar.gz")
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Run corpus.py with --download to get {name}")
            root.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=60) as f:
                buf = f.read(8000000)
            if hashlib.sha256(buf).hexdigest() != checksum:
                raise ValueError(name)
            path.write_bytes(buf)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(name)
        with tarfile.open(path, "r:gz") as archive:
            for split, files in FILES[name].items():
                folder = root / split / name
                folder.mkdir(parents=True, exist_ok=True)
                for fname in files:
                    text = archive.extractfile(prefix + fname).read()
                    text.decode("utf-8")
                    (folder / fname).write_bytes(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    prepare(args.data, args.download)
