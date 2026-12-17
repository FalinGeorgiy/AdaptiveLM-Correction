"""Small physical networks with equal recipe search budgets and fresh test files."""

import argparse
import gc
import importlib.metadata
import json
import math
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

import capacity_plan as p
from capacity_data import data, permute
from model import LM, Config, evaluate, make_update
from stream_data import sha
from train import digest, flat


def save(path, doc):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def network(depth):
    return LM(Config(width=p.WIDTH, layers=depth, split=2, batch=p.BATCH))


def restore(depth, path, expected):
    m = network(depth)
    m.load_weights(str(path))
    mx.eval(m.parameters())
    if digest(flat(m)) != expected:
        raise ValueError("Restored weights differ")
    return m


def rate(recipe, i, n):
    peak, warm, _ = recipe
    if i <= warm:
        return peak * i / warm
    return peak * (0.55 + 0.45 * math.cos(math.pi * (i - warm) / (n - warm)))


def fit(rows, valid, seed, depth, choice, path=None):
    if len(rows) % p.BATCH or len(rows) // p.BATCH % p.CHECK:
        raise ValueError("Need complete measurement intervals")
    recipe = p.GRID[choice]
    gc.collect()
    mx.synchronize()
    mx.reset_peak_memory()
    start = clock()
    mx.random.seed(seed)
    m = network(depth)
    for layer in m.prefix.layers + m.tail.layers:
        for projection in (layer.attention.out_proj, layer.linear2):
            projection.weight = projection.weight * recipe[2]
    mx.eval(m.parameters())
    initial = digest(flat(m))
    params = sum(v.size for v in flat(m).values())
    opt = optim.AdamW(learning_rate=recipe[0], weight_decay=0.01, bias_correction=True)
    opt.init(m.trainable_parameters())
    mx.eval(opt.state)
    update = make_update(m, opt, p.BATCH)
    batches = rows.reshape(-1, p.BATCH, 129)
    curve = []
    for i, b in enumerate(batches, 1):
        loss = update(
            mx.array(b, mx.int32),
            None,
            mx.array(rate(recipe, i, len(batches)), mx.float32),
        )
        mx.eval(m.parameters(), opt.state, loss)
        if i % p.CHECK == 0:
            s = evaluate(m, valid)
            if not math.isfinite(s["bpb"]):
                raise ValueError("Invalid loss")
            curve.append(dict(step=i, elapsed_s=clock() - start, **s))
            if i % 2048 == 0:
                print(
                    seed,
                    depth,
                    choice,
                    i,
                    round(s["bpb"], 5),
                    round(curve[-1]["elapsed_s"], 1),
                    flush=True,
                )
    record = dict(
        seed=seed,
        depth=depth,
        recipe=choice,
        parameters=params,
        initial=initial,
        fit_s=clock() - start,
        peak=mx.get_peak_memory(),
        curve=curve,
    )
    if path:
        final = digest(flat(m))
        mx.save_safetensors(str(path), flat(m))
        del m, opt, update
        restored = restore(depth, path, final)
        score = evaluate(restored, valid)
        if any(abs(score[k] - curve[-1][k]) > 1e-6 for k in ("accuracy", "bpb")):
            raise ValueError("Reloaded scores differ")
        record.update(
            final=final, total_s=clock() - start, file_bytes=path.stat().st_size
        )
    record["order"] = sha(rows.tobytes())
    return record


def run(root, download, out):
    if mx.default_device() != mx.gpu:
        raise RuntimeError("GPU required")
    arrays, info = data(root, download)
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    src = Path(__file__).parent
    names = (
        "capacity_plan.py",
        "capacity_data.py",
        "capacity_train.py",
        "capacity_protocol.md",
        "stream_data.py",
        "model.py",
        "train.py",
        "correction.py",
    )
    meta = dict(
        hardware=mx.device_info()["device_name"],
        mlx=importlib.metadata.version("mlx"),
        numpy=np.__version__,
        sources={k: sha((src / k).read_bytes()) for k in names},
        **info,
    )
    save(out / "manifest.json", meta)
    dev = permute(arrays["train"], p.DEV_SEED)[: p.TUNE * p.BATCH]
    grid = []
    for i in range(len(p.GRID)):
        for depth in p.order(i):
            grid.append(fit(dev, arrays["tune"], p.DEV_SEED, depth, i))
            save(out / "grid.json", grid)
    # Choose the validation winner independently for each depth before any paired fit.
    best = {
        d: min(
            (r for r in grid if r["depth"] == d),
            key=lambda r: (r["curve"][-1]["bpb"], r["recipe"]),
        )["recipe"]
        for d in p.DEPTHS
    }
    print("Selected", best, flush=True)
    records = {}
    for i, seed in enumerate(p.SEEDS):
        rows = permute(arrays["train"], seed)
        for depth in p.order(i):
            key = f"{seed}-{depth}"
            r = fit(
                rows,
                arrays["watch"],
                seed,
                depth,
                best[depth],
                out / (key + ".safetensors"),
            )
            save(out / "runs" / (key + ".json"), r)
            records[key] = r
    for key, r in records.items():
        m = restore(r["depth"], out / (key + ".safetensors"), r["final"])
        r["test"] = evaluate(m, arrays["test"])
        save(out / "runs" / (key + ".json"), r)
        del m
    print("Scored all eight models", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.data, args.download, args.out)
