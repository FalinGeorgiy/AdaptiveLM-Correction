"""Small-scale causal language-model experiments on independent files of bytes."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from bench import save
from count_train import COUNT, RECIPES, WIDE, ContextConfig, train_model
from growth_design import ARMS
from growth_train import fit as fit_growth
from horizon_bench import fit as fit_horizon
from model import LM, Config, evaluate
from sampling_bench import CANDIDATES, fit_sampled
from suffix_init import LONG, MID
from train import METHODS, digest, fit, flat

HORIZON = {
    "suffix-" + k: (MID if k == "compact" else WIDE)
    for k in ("compact", "wide", "middle", "late")
}
HORIZON.update(
    {
        "extended-" + k: (LONG if k == "compact" else WIDE)
        for k in ("wide", "late", "compact")
    }
)
DENSE = {**RECIPES, **dict.fromkeys(ARMS, WIDE), **HORIZON}


def windows(files, context, exclude=None):
    seen = set() if exclude is None else set(map(bytes, exclude))
    rows = []
    for f in files:
        buf = f.read_bytes()
        for i in range(0, len(buf) - context, context + 1):
            v = buf[i : i + context + 1]
            if v not in seen:
                seen.add(v)
                rows.append(v)
    if not rows:
        raise ValueError("No complete unique windows")
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), context + 1)


def restore(config, path, expected):
    m = LM(config)
    w = mx.load(str(path))
    if digest(w) != expected:
        raise ValueError("Weight fingerprint mismatch")
    m.load_weights(list(w.items()))
    m.eval()
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    t = sub.add_parser("train")
    for arg in ("train", "valid"):
        t.add_argument("--" + arg, type=Path, required=True, nargs="+")
    t.add_argument(
        "--mode",
        choices=(*METHODS, *CANDIDATES, "count", *DENSE),
        default="full",
    )
    t.add_argument(
        "--epochs",
        type=int,
        help="Fixed at 0 for direct and 1 for context, wide and growth modes. Suffix and extended modes default to 3, count to 4, other modes to 12",
    )
    t.add_argument(
        "--warm",
        type=int,
        help="Full epochs before enabling caching or sampling",
    )
    t.add_argument("--seed", type=int, default=611)
    t.add_argument(
        "--limit",
        type=int,
        help="Maximum training windows before rounding down to full batches",
    )
    t.add_argument("--out", type=Path, required=True)
    t.add_argument(
        "--mix", type=float, default=0.8, help="Backward transport fraction (0 to 1)"
    )
    t.add_argument(
        "--shrink", type=float, default=4.0, help="Smoothing count for byte statistics"
    )
    e = sub.add_parser("evaluate")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--test", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    mx.set_cache_limit(256 * 1024**2)
    if args.action == "train":
        if args.mode in ("count", *DENSE) and args.warm is not None:
            parser.error("--warm only applies to cache or sampling schedules")
        if not (0 <= args.mix <= 1 and np.isfinite(args.shrink) and args.shrink > 0):
            parser.error("Invalid correction values")
        if args.mode in (*CANDIDATES, "count", *DENSE) and (
            args.mix != 0.8 or args.shrink != 4.0
        ):
            parser.error("--mix and --shrink only apply to cache corrections")
        if args.out.exists():
            parser.error("Use a new output directory")
        if {f.resolve() for f in args.train} & {f.resolve() for f in args.valid}:
            parser.error("Keep validation separate")
        if args.mode in DENSE:
            cfg = DENSE[args.mode]
            if args.mode in HORIZON:
                epochs = 3 if args.epochs is None else args.epochs
                if epochs < 1:
                    parser.error("Use a positive number of epochs")
                cfg = replace(cfg, epochs=epochs)
            elif args.epochs is not None and args.epochs != cfg.epochs:
                parser.error(f"{args.mode} requires --epochs {cfg.epochs}")
        else:
            if args.epochs is None:
                args.epochs = COUNT.epochs if args.mode == "count" else Config.epochs
            if args.warm is None:
                args.warm = Config.warm
            if args.epochs < 4:
                parser.error("Use at least four epochs")
            if not 1 <= args.warm < args.epochs:
                parser.error("Use 1 <= warm < epochs")
            cfg = Config(
                epochs=args.epochs,
                warm=args.warm,
                lr=COUNT.lr if args.mode == "count" else Config.lr,
            )
        val = windows(args.valid, cfg.context)
        x = windows(args.train, cfg.context, val)
        size = min(len(x), args.limit if args.limit is not None else len(x))
        size = (size // cfg.batch) * cfg.batch
        if size < cfg.batch:
            parser.error(f"Need at least {cfg.batch} distinct training windows")
        x = x[np.random.default_rng(args.seed).permutation(len(x))[:size]]
        method = args.mode
        print(
            f"Training windows {len(x)}, validation {len(val)}, method {method}",
            flush=True,
        )
        if method in HORIZON:
            if size < 2 * cfg.batch:
                parser.error(
                    f"{method} needs at least {2 * cfg.batch} training windows"
                )
            steps = cfg.epochs * (size // cfg.batch)
            model, r = fit_horizon(
                x,
                val,
                method.split("-", 1)[1],
                args.seed,
                steps=steps,
                extended=method.startswith("extended-"),
            )
            r["method"] = method
            print(
                f"{steps} steps, {r['compact_steps']} compact, {r['elapsed_s']:.3f} s, final validation {r['curve'][-1]['bpb']:.5f} BPB",
                flush=True,
            )
        elif method in ARMS and method != "wide":
            if size < 2 * cfg.batch:
                parser.error(
                    f"{method} needs at least {2 * cfg.batch} training windows"
                )
            model, r = fit_growth(x, val, method, args.seed, cfg, verbose=True)
        elif method in ("count", *DENSE):
            model, r = train_model(x, val, method, args.seed, cfg, verbose=True)
        elif method in CANDIDATES:
            model, r = fit_sampled(x, val, method, args.seed, cfg, verbose=True)
            r["candidates"] = CANDIDATES[method]
        else:
            model, r = fit(
                x,
                val,
                method,
                args.seed,
                cfg,
                verbose=True,
                audit=False,
                mix=args.mix,
                shrink=args.shrink,
            )
            r.update(mix=args.mix, shrink=args.shrink)
        args.out.mkdir(parents=True)
        mx.save_safetensors(str(args.out / "model.safetensors"), flat(model))
        save(args.out / "run.json", dict(config=asdict(cfg), stats=r))
    else:
        d = json.loads((args.model / "run.json").read_text())
        config_type = ContextConfig if d["stats"]["method"] in DENSE else Config
        cfg = config_type(**d["config"])
        m = restore(cfg, args.model / "model.safetensors", d["stats"]["final"])
        print(json.dumps(evaluate(m, windows(args.test, cfg.context)), indent=2))


if __name__ == "__main__":
    main()
