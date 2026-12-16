"""Compare complete 96-step schedules with validation trajectories on splits D, E and F."""

import argparse
import hashlib
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

import extended_design as ext
import suffix_init
import wide_init
from bench import ROOT, read, save, setup
from count_train import WIDE, adamw
from extended_data import split_e, split_f
from growth_train import calibrated_step, switch
from horizon_data import split_d
from horizon_design import EVERY, SCREEN, STEPS, SWITCH, TARGET, choose, orders
from model import LM, evaluate, make_update
from suffix_init import LONG, MID
from train import digest, flat, validate


def fit(
    train,
    valid,
    mode,
    seed,
    *,
    wide=WIDE,
    steps=STEPS,
    every=EVERY,
    extended=False,
    scale_only=False,
):
    validate(train, wide)
    if scale_only and (extended or mode != "wide"):
        raise ValueError("Scaling alone applies to four-byte full width")
    if (
        mode not in SWITCH
        or (extended and mode not in ("wide", "late", "compact"))
        or steps < 2
        or every < 1
        or len(train) < 2 * wide.batch
        or len(valid) == 0
        or valid.dtype != np.uint8
        or valid.ndim != 2
        or valid.shape[1] != 129
        or set(map(bytes, train)) & set(map(bytes, valid))
    ):
        raise ValueError("Invalid training design or data")
    start_wide = steps * SWITCH[mode] // STEPS
    if mode in ("middle", "late") and not 0 < start_wide < steps:
        raise ValueError("Need both stages")
    mx.synchronize()
    mx.reset_peak_memory()
    start = clock()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    batches = len(train) // wide.batch
    ids = np.concatenate(
        [rng.permutation(len(train)) for _ in range(math.ceil(steps / batches))]
    )
    data = train[ids[: steps * wide.batch]].reshape(steps, wide.batch, 129)
    order = hashlib.sha256(data.tobytes()).hexdigest()
    large = None
    if mode != "compact":
        large = LM(wide)
        mx.eval(large.parameters())
    wide_hash = digest(flat(large)) if large is not None else None
    if mode == "previous":
        m = large
        wide_init.initialize(m, train)
    else:
        m = LM(LONG if extended else MID)
        suffix_init.initialize(m, train, extended=extended)
    mx.eval(m.parameters())
    prior_hash = digest(flat(m))
    build_s = clock() - start
    curve = []
    calibration = []
    probe = mx.array(train[:2, :-1], mx.int32)
    gap = None
    switch_s = 0.0
    losses = []

    def score(step):
        # Apply the same readout correction to both arms. Restore the exact
        # training weight until the last score, then save the corrected head.
        if extended or scale_only:
            head = m.tail.head.weight
            m.tail.head.weight = ext.SCALE * head
        scores = evaluate(m, valid)
        if (extended or scale_only) and step < steps:
            m.tail.head.weight = head
        mx.synchronize()
        curve.append(
            dict(step=step, wide=m is large, elapsed_s=clock() - start, **scores)
        )
        if steps == STEPS and step % 32 == 0:
            print(
                seed,
                mode,
                step,
                round(scores["bpb"], 6),
                round(curve[-1]["elapsed_s"], 2),
                flush=True,
            )
        if not math.isfinite(scores["bpb"]):
            raise FloatingPointError("Invalid validation")

    for step in range(steps):
        if step == start_wide and mode != "previous":
            mark = clock()
            gap = switch(m, large, probe)
            m = large
            mx.eval(m.parameters())
            switch_s = clock() - mark
        if not step:
            score(0)
        first = step == 0 or step == start_wide
        if first:
            opt = adamw(wide.lr)
            opt.init(m.trainable_parameters())
            mx.eval(opt.state)
            update = make_update(m, opt, wide.batch)
        batch = mx.array(data[step], mx.int32)
        decay = 0.55 + 0.45 * math.cos(math.pi * step / (steps - 1))
        if extended and m is not large:
            loss = update(batch, None, mx.array(ext.COMPACT_PEAK * decay, mx.float32))
        elif first:
            other = mx.array(data[(step + 1) % steps, :8, :-1], mx.int32)
            loss, trace = calibrated_step(m, update, batch, other, decay)
            calibration.append(dict(step=step + 1, **trace))
            peak = trace["peak"]
        else:
            loss = update(batch, None, mx.array(peak * decay, mx.float32))
        mx.eval(loss, m.parameters(), opt.state)
        losses.append(loss.item())
        if (step + 1) % every == 0 or step + 1 == steps:
            score(step + 1)
        if step + 1 == start_wide and start_wide < steps:
            del opt, update
    elapsed = clock() - start
    if not math.isfinite(sum(losses)):
        raise FloatingPointError("Invalid training loss")
    peak_bytes = mx.get_peak_memory()
    weights = flat(m)
    return m, dict(
        method=mode,
        **(
            dict(readout_scale=ext.SCALE, compact_peak=ext.COMPACT_PEAK)
            if extended
            else (dict(readout_scale=ext.SCALE) if scale_only else {})
        ),
        seed=seed,
        parameters=sum(w.size for w in weights.values()),
        compact_steps=start_wide,
        order=order,
        wide_hash=wide_hash,
        prior_hash=prior_hash,
        steps=steps,
        elapsed_s=elapsed,
        peak_mlx_bytes=peak_bytes,
        build_s=build_s,
        switch_s=switch_s,
        max_logit_gap=gap,
        train_nll=losses,
        calibration=calibration,
        curve=curve,
        final=digest(weights),
    )


def run(
    data,
    out,
    screen=None,
    download=False,
    require_cuda=False,
    extended=False,
    recipes=False,
):
    if recipes and (extended or screen):
        raise ValueError("Select exactly one experiment")
    if extended and screen:
        raise ValueError("The extended schedule has no screen")
    if require_cuda and (not mx.cuda.is_available() or mx.default_device() != mx.gpu):
        raise RuntimeError("CUDA required")
    out.mkdir(parents=True, exist_ok=False)
    sets = setup(data, out / "base", download)
    sampler = split_f if recipes else (split_e if extended else split_d)
    d = sampler(data, sets, download)
    meta = read(out / "base/manifest.json")
    for key in ("config", "mix", "shrink"):
        del meta[key]
    meta["datasets"]["f" if recipes else ("e" if extended else "d")] = {
        k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in d.items()
    }
    for name in (
        "count_train.py",
        "count_init.py",
        "wide_init.py",
        "context_init.py",
        "grow.py",
        "growth_design.py",
        "growth_train.py",
        "suffix_init.py",
        "generalization.py",
        "horizon_data.py",
        "horizon_design.py",
        "horizon_bench.py",
        "horizon_protocol.md",
    ):
        meta["sources"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for name in (
        "extended_design.py",
        "extended_data.py",
        "extended_protocol.md",
        "recipes_protocol.md",
    ):
        meta["sources"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    meta.update(
        steps=STEPS,
        every=EVERY,
        target=ext.RECIPE_TARGET if recipes else (ext.TARGET if extended else TARGET),
        mid=asdict(LONG if extended or recipes else MID),
        wide=asdict(WIDE),
        epochs=STEPS * WIDE.batch // len(d["train"]),
    )
    schedule = {"185701": list(SCREEN)}
    if screen:
        dev = read(screen / "manifest.json")
        if (
            any(
                dev[k] != meta[k]
                for k in ("sources", "datasets", "hardware", "mlx", "numpy")
            )
            or dev["orders"] != schedule
        ):
            raise ValueError("Different screen inputs")
        results = {k: read(screen / "runs" / f"185701-{k}.json") for k in SCREEN}
        schedule = orders(choose(results))
        meta["screen"] = {
            k: hashlib.sha256(
                (screen / "runs" / f"185701-{k}.json").read_bytes()
            ).hexdigest()
            for k in SCREEN
        }
    meta.update(orders=schedule, phase="confirm" if screen else "screen")
    if extended or recipes:
        schedule = ext.RECIPE_ORDERS if recipes else ext.ORDERS
        meta.update(
            phase="recipes" if recipes else "extended",
            orders=schedule,
            readout_scale=ext.SCALE,
            compact_peak=ext.COMPACT_PEAK,
        )
    if recipes:
        meta["wide_prior"] = asdict(MID)
    save(out / "manifest.json", meta)
    (out / "runs").mkdir()
    print("Starting", meta["phase"], meta["hardware"], schedule, flush=True)

    def options(arm):
        return dict(
            extended=extended or (recipes and arm == "late"),
            scale_only=recipes and arm == "wide",
        )

    for name in ("wide", "late" if extended or recipes else "middle"):
        fit(
            sets["a"]["train"][:64],
            sets["a"]["valid"][:32],
            name,
            23,
            steps=2,
            every=2,
            **options(name),
        )
    for key, arms in schedule.items():
        seen = set()
        for arm in arms:
            m, r = fit(d["train"], d["valid"], arm, int(key), **options(arm))
            seen.add(r["order"])
            if screen or extended or recipes:
                r["test"] = evaluate(m, d["test"])
            del m
            save(out / "runs" / f"{key}-{arm}.json", r)
            print(
                key,
                arm,
                round(r["elapsed_s"], 3),
                [round(x["bpb"], 5) for x in r["curve"]],
                flush=True,
            )
        if len(seen) != 1:
            raise ValueError("Different batch streams")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--screen", type=Path)
    p.add_argument("--recipes", action="store_true")
    p.add_argument("--extended", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--require-cuda", action="store_true")
    run(**vars(p.parse_args()))
