"""One three-epoch CLI round trip per schedule, including writing and reloading."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx

from bench import ROOT, load_data, read, save
from horizon_data import split_d

SEED = 519257
ARMS = ("extended-late", "extended-wide")


def verify(r, restored):
    final = r["curve"][-1]
    if not (
        r["parameters"] == 113849856
        and r["steps"] == len(r["train_nll"]) == 96
        and final["wide"]
        and final["step"] == 96
        and restored["tokens"] == final["tokens"] == 12288
        and restored["accuracy"] == final["accuracy"]
        and math.isclose(restored["bpb"], final["bpb"], rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError("Unexpected final architecture or restored score")


def run(data, out, download=False, require_cuda=False):
    if require_cuda and (not mx.cuda.is_available() or mx.default_device() != mx.gpu):
        raise RuntimeError("CUDA required")
    out.mkdir(parents=True, exist_ok=False)
    d = split_d(data, load_data(data, download), download)
    meta = dict(
        hardware=mx.device_info()["device_name"],
        phase="checkpoint",
        seed=SEED,
        order=list(ARMS),
        datasets={
            k: hashlib.sha256(d[k].tobytes()).hexdigest() for k in ("train", "valid")
        },
        sources={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob("*.py"))
            if not p.name.startswith("test_")
        },
    )
    save(out / "manifest.json", meta)
    records = out / "runs"
    records.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as name:
        root = Path(name)
        train, valid = root / "train.bin", root / "valid.bin"
        train.write_bytes(d["train"].tobytes())
        valid.write_bytes(d["valid"].tobytes())
        cmd = [sys.executable, "-u", str(ROOT / "local.py")]
        seen = set()
        for arm in ARMS:
            dest = root / arm
            start = clock()
            subprocess.run(
                [
                    *cmd,
                    "train",
                    "--mode",
                    arm,
                    "--seed",
                    str(SEED),
                    "--epochs",
                    "3",
                    "--train",
                    str(train),
                    "--valid",
                    str(valid),
                    "--out",
                    str(dest),
                ],
                check=True,
            )
            written = clock()
            # Re-score the same validation file via the public loader. The
            # independent test files never enter either subprocess.
            output = subprocess.check_output(
                [*cmd, "evaluate", "--model", str(dest), "--test", str(valid)]
            )
            stop = clock()
            restored = json.loads(output)
            stats = read(dest / "run.json")["stats"]
            verify(stats, restored)
            seen.add(tuple(stats[k] for k in ("wide_hash", "prior_hash", "order")))
            record = dict(
                stats=stats,
                restored_validation=restored,
                save_inclusive_s=written - start,
                reload_eval_s=stop - written,
                round_trip_s=stop - start,
                checkpoint_bytes=(dest / "model.safetensors").stat().st_size,
            )
            save(records / f"{arm}.json", record)
            print(
                arm,
                round(record["round_trip_s"], 3),
                round(restored["bpb"], 6),
                record["checkpoint_bytes"],
                flush=True,
            )
        if len(seen) != 1:
            raise ValueError("Unmatched starts or batches")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    run(**vars(p.parse_args()))
