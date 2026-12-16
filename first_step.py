"""One-step interventions on validation only. These are diagnostics, never timing trials."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

import wide_init
from bench import ROOT, read, save, setup
from count_train import WIDE, adamw
from model import LM, evaluate, make_update
from optimizer_bench import Hybrid, hidden
from optimizer_design import ORDERS, PEAK, split
from train import digest, flat


def probe(data, seed, mode):
    train, valid = data["train"], data["valid"]
    rng = np.random.default_rng(seed)
    groups = train[rng.permutation(len(train))].reshape(-1, 8, 129)
    batches = groups[rng.permutation(len(groups))].reshape(-1, 32, 129)
    mx.synchronize()
    mx.reset_peak_memory()
    start = perf_counter()
    mx.random.seed(seed)
    m = LM(WIDE)
    mx.eval(m.parameters())
    if mode.startswith("adaptive"):
        wide_init.initialize(m, train)
    before = flat(m)
    fp = digest(before)
    initial = evaluate(m, valid)
    rate = WIDE.lr if mode.endswith("-low") else PEAK
    opt = (Hybrid if mode.endswith("-muon") else adamw)(rate)
    opt.init(m.trainable_parameters())
    mx.eval(opt.state)
    update = make_update(m, opt, 32)
    loss = update(mx.array(batches[0], mx.int32), None, mx.array(rate, mx.float32))
    mx.eval(loss, m.parameters(), opt.state)
    after = flat(m)
    scores = {"initial": initial, "all": evaluate(m, valid)}
    matrices = {k for k, w in before.items() if hidden(k, w)}
    if len(matrices) != 96:
        raise ValueError("Wrong partition")
    for name, use_hidden in [("hidden_only", True), ("rest_only", False)]:
        m.load_weights(
            [
                (k, after[k] if (k in matrices) == use_hidden else w)
                for k, w in before.items()
            ]
        )
        scores[name] = evaluate(m, valid)
    mx.synchronize()
    return dict(
        seed=seed,
        split=split(seed),
        method=mode,
        start=fp,
        order=hashlib.sha256(batches.tobytes()).hexdigest(),
        lr=rate,
        train_nll=loss.item(),
        valid=scores,
        diagnostic_s=perf_counter() - start,
        peak_mlx_bytes=mx.get_peak_memory(),
    )


def run(data, out, download=False, require_cuda=False):
    if require_cuda and (not mx.cuda.is_available() or mx.default_device() != mx.gpu):
        raise RuntimeError("CUDA required")
    out.mkdir(parents=True, exist_ok=False)
    sets = setup(data, out / "base", download)
    meta = read(out / "base/manifest.json")
    for key in ("config", "mix", "shrink"):
        del meta[key]
    meta["orders"] = {s: arms + ["adaptive-adamw-low"] for s, arms in ORDERS.items()}
    for file in (
        "context_init.py",
        "wide_init.py",
        "count_init.py",
        "count_train.py",
        "optimizer_design.py",
        "optimizer_bench.py",
        "first_step.py",
    ):
        meta["sources"][file] = hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
    save(out / "manifest.json", meta)
    (out / "runs").mkdir()
    for s, arms in meta["orders"].items():
        for arm in arms:
            rec = probe(sets[split(int(s))], int(s), arm)
            save(out / "runs" / f"{s}-{arm}.json", rec)
            print(s, arm, round(rec["valid"]["all"]["bpb"], 4), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    run(**vars(p.parse_args()))
