"""One-pass training with checkpoint verification on public or local code."""

import argparse
import gc
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch

from depth_data import larger, local_rows
from stream_bench import fingerprint, fit, save, score
from stream_data import sha
from stream_model import StreamLM
from stream_plan import BATCH

SEED = 927181
ORDER = ("grow", "full")


def restore(path, expected):
    model = StreamLM()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if fingerprint(model) != expected:
        raise ValueError("Restored weight hash differs")
    return model


def train_and_check(arrays, out, seed, arm):
    path = out / f"{arm}.pt"
    start = clock()
    m, r = fit(
        arrays["train"], arrays["valid"], seed, arm, total=len(arrays["train"]) // BATCH
    )
    torch.save(m.state_dict(), path)
    del m
    torch.cuda.synchronize()
    saved = clock()
    m = restore(path, r["final"]).cuda().eval()
    valid = score(m, torch.tensor(arrays["valid"], device="cuda", dtype=torch.long))
    stop = clock()
    if any(v != r["curve"][-1][k] for k, v in valid.items()):
        raise ValueError("Reloaded validation mismatch")
    r.update(
        through_save_s=saved - start,
        through_reload_s=stop - start,
        checkpoint_bytes=path.stat().st_size,
        reloaded_validation=valid,
        train_nll=[round(x, 6) for x in r["train_nll"]],
    )
    r["test"] = score(m, torch.tensor(arrays["test"], device="cuda", dtype=torch.long))
    save(out / "runs" / f"{seed}-{arm}.json", r)
    print(
        "Verified", arm, "through reload", round(r["through_reload_s"], 2), flush=True
    )
    return r


def run(arrays, files, out, seed, arms, public):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    root = Path(__file__).parent
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    sources = (
        "stream_data.py",
        "stream_model.py",
        "stream_plan.py",
        "stream_bench.py",
        "depth_data.py",
        "depth_train.py",
        "depth_protocol.md",
    )
    save(
        out / "manifest.json",
        dict(
            hardware=torch.cuda.get_device_name(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            numpy=np.__version__,
            seed=seed,
            order=list(arms),
            public=public,
            files=files,
            windows={k: len(v) for k, v in arrays.items()},
            data={k: sha(x.tobytes()) for k, x in arrays.items()},
            sources={k: sha((root / k).read_bytes()) for k in sources},
        ),
    )
    print(
        torch.cuda.get_device_name(),
        len(arrays["train"]) // BATCH,
        "steps",
        arms,
        flush=True,
    )
    if len(arms) > 1 or arms == ("four",):
        for arm in arms:
            fit(
                arrays["train"],
                arrays["valid"][:32],
                339,
                arm,
                True,
                total=len(arrays["train"]) // BATCH,
            )
    seen = set()
    for arm in arms:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        r = train_and_check(arrays, out, seed, arm)
        start = r["curve"][0]
        seen.add((r["initial"], r["order"], start["bpb"], start["accuracy"]))
        if len(seen) != 1:
            raise ValueError("Unmatched starts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--arm", choices=("full", "grow", "four", "both"), default="both")
    p.add_argument("--seed", type=int, default=SEED)
    for k in ("train", "valid", "test"):
        p.add_argument("--" + k, nargs="+", type=Path)
    args = p.parse_args()
    files = {k: getattr(args, k) for k in ("train", "valid", "test")}
    if args.data:
        if any(files.values()):
            p.error("Use --data or local files separately")
        arrays, info = larger(args.data, args.download)
    else:
        if args.download or not all(files.values()):
            p.error("Provide --data or all of --train, --valid and --test")
        arrays, info = local_rows(files), None
    run(
        arrays,
        info,
        args.out,
        args.seed,
        ORDER if args.arm == "both" else (args.arm,),
        bool(args.data),
    )
