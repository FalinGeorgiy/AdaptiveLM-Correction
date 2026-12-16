"""One row per three-epoch fit. Blank entries mean unmeasured or inapplicable."""

import argparse
import csv
import json
import sys
from pathlib import Path

from horizon_report import check_run, first_hit, flops, load, require
from research import params


def read(path):
    return json.loads(path.read_bytes())


def rows(root):
    for phase in ("screen", "confirm", "extended", "recipes", "checkpoint"):
        folder = root / phase
        meta = read(folder / "manifest.json")
        cli = phase == "checkpoint"
        orders = {str(meta["seed"]): meta["order"]} if cli else meta["orders"]
        dataset = {"recipes": "F", "extended": "E"}.get(phase, "D")
        for key, arms in orders.items():
            hashes = set()
            for position, k in enumerate(arms, 1):
                name = k if cli else f"{key}-{k}"
                path = folder / "runs" / (name + ".json")
                record = read(path)
                mode = k.removeprefix("extended-")
                r = record["stats"] if cli else record
                if cli:
                    check_run(dict(r, method=mode), key, mode, "checkpoint")
                hashes.add(r["order"])
                curve = r["curve"]
                final = curve[-1]
                best = min(curve, key=lambda e: e["bpb"])
                test = r.get("test", {})
                hit = first_hit(r, meta["target"]) if not cli else None
                extended = phase in ("checkpoint", "extended") or (
                    phase == "recipes" and mode == "late"
                )
                small = params(256, 15 if extended else 6)
                yield dict(
                    phase=phase,
                    split=dataset,
                    seed=key,
                    position=position,
                    mode=k,
                    history_bytes=8 if extended else 3 if mode == "previous" else 4,
                    output_multiplier=r.get("readout_scale", 1.0),
                    optimizer="AdamW",
                    train_windows=1024,
                    epochs=3,
                    steps=r["steps"],
                    batch=32,
                    targets=393216,
                    compact_steps=r["compact_steps"],
                    wide_steps=r["steps"] - r["compact_steps"],
                    compact_parameters=small if r["compact_steps"] else None,
                    final_parameters=r["parameters"],
                    fit_s=r["elapsed_s"],
                    through_save_s=record.get("save_inclusive_s"),
                    through_reload_eval_s=record.get("round_trip_s"),
                    peak_mlx_bytes=r["peak_mlx_bytes"],
                    training_tflop_proxy=flops(r, small),
                    initial_valid_bpb=curve[0]["bpb"],
                    minimum_valid_bpb=best["bpb"],
                    best_step=best["step"],
                    final_valid_bpb=final["bpb"],
                    valid_accuracy=final["accuracy"],
                    valid_targets=final["tokens"],
                    test_bpb=test.get("bpb"),
                    test_accuracy=test.get("accuracy"),
                    test_targets=test.get("tokens"),
                    target_bpb=meta.get("target"),
                    first_wide_hit_step=hit["step"] if hit else None,
                    first_wide_hit_s=hit["elapsed_s"] if hit else None,
                    hardware=meta["hardware"],
                    order_sha256=r["order"],
                    final_sha256=r["final"],
                    log=path.relative_to(root).as_posix(),
                )
            require(len(hashes) == 1, "Mismatched batch order")


def checkpoint(root):
    folder = root / "checkpoint"
    meta = read(folder / "manifest.json")
    require(meta["order"] == ["extended-late", "extended-wide"], "Different CLI order")
    seen = set()
    times = []
    print("# Saving and reloading the 113.85M model\n")
    print(
        "A single validation-only check with seed 519257. Both jobs use the same eight-byte prior and three epochs. The late job runs first. No model selection, independent test or confidence interval.\n"
    )
    print(
        "| Schedule | Fit (s) | Through save (s) | Reload and score (s) | Total (s) | Checkpoint bytes | Reloaded BPB | Validation accuracy |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mode in meta["order"]:
        x = read(folder / "runs" / (mode + ".json"))
        r, v = x["stats"], x["restored_validation"]
        last = r["curve"][-1]
        seen.add((r["order"], r["prior_hash"], r["wide_hash"]))
        a, b, c = x["save_inclusive_s"], x["reload_eval_s"], x["round_trip_s"]
        require(
            a >= r["elapsed_s"] > 0
            and b > 0
            and abs(c - a - b) < 1e-6
            and r["method"] == mode,
            "Invalid command timer",
        )
        require(
            last["accuracy"] == v["accuracy"]
            and abs(last["bpb"] - v["bpb"]) <= 1e-6
            and v["tokens"] == 12288,
            "Restored score differs",
        )
        times.append(c)
        print(
            f"| {mode} | {r['elapsed_s']:.2f} | {a:.2f} | {b:.2f} | {c:.2f} | {x['checkpoint_bytes']:,} | {v['bpb']:.5f} | {v['accuracy']:.3%} |"
        )
    require(len(seen) == 1, "Different CLI initialization")
    print(
        f"\nThe full-width command took {times[1] / times[0]:.2f}× as long through reload. Times include process startup, final weight fingerprints, local disk I/O and rescoring validation after the loader verified the saved weights. They exclude preparing shared data and installing the environment. The local CLI adds a shared initial permutation. This check is separate from the [four paired trials](extended.md).\n"
    )
    print(
        "[Measured script](../../checkpoint_check.py) · [Raw logs](checkpoint/runs/) · [Reproduction](../../BENCHMARKS.md)"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", action="store_true")
    args = p.parse_args()
    if args.checkpoint:
        checkpoint(args.root)
    else:
        for extended, recipes in ((False, False), (True, False), (False, True)):
            load(args.root, extended, recipes)
        data = list(rows(args.root))
        require(len(data) == 35, "Missing trials")
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(data[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data)
