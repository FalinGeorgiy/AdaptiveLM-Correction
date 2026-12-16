"""Re-evaluate the first paired checkpoints from both splits with no training cache."""

import argparse
import hashlib
from pathlib import Path

from bench import load_data, read, save, split
from local import restore
from model import Config, evaluate


def verify(data, out):
    inputs = load_data(data)
    meta = read(out / "manifest.json")
    checked = {}
    for seed in (611, 621):
        d = inputs[split(seed)]
        for k, x in d.items():
            if (
                hashlib.sha256(x.tobytes()).hexdigest()
                != meta["datasets"][split(seed)][k]
            ):
                raise ValueError(f"Different {k} inputs")
        for arm in meta["orders"][str(seed)]:
            key = f"{seed}-{arm}"
            r = read(out / "runs" / (key + ".json"))
            model = restore(
                Config(**meta["config"]),
                out / "weights" / (key + ".safetensors"),
                r["final"],
            )
            deltas = []
            for name, expected in [
                ("valid", r["epochs"][-1]["valid"]),
                ("test", r["test"]),
            ]:
                s = evaluate(model, d[name])
                delta = abs(expected["bpb"] - s["bpb"])
                if delta > 1e-5 or expected["accuracy"] != s["accuracy"]:
                    raise ValueError((key, delta))
                deltas.append(delta)
            checked[key] = dict(max_bpb_delta=max(deltas), hash=r["final"])
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    checks = verify(args.data, args.out)
    save(args.out / "verified.json", checks)
    print(
        "Restored",
        len(checks),
        "max BPB delta",
        max(x["max_bpb_delta"] for x in checks.values()),
    )
