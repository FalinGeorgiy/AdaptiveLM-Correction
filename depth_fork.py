"""Branch three continuations from an identical prefix, using validation only."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch

import stream_plan as p
from depth_data import larger
from stream_bench import (
    batch_order,
    fingerprint,
    neutral,
    optimizer,
    save,
    score,
    update,
)
from stream_data import sha
from stream_model import StreamLM

SEED, SWITCH, TOTAL = 638129, 3072, 4096
ORDER = ("grow", "four", "ramp")


def multiplier(offset):
    if offset < 1:
        raise ValueError("Expected a positive tail update")
    return min(1, offset / 128) / math.sqrt(p.DEPTH - p.INITIAL)


def state_hash(model, opt, scaler):
    h = hashlib.sha256()
    h.update(json.dumps(scaler.state_dict(), sort_keys=True).encode())
    for name, param in model.named_parameters():
        for key, tensor in sorted(opt.state.get(param, {}).items()):
            h.update(f"{name}/{key}/{tensor.dtype}/{tuple(tensor.shape)}".encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def branch(model, opt, scaler):
    clone = copy.deepcopy(model)
    other = optimizer(clone)
    other.load_state_dict(copy.deepcopy(opt.state_dict()))
    amp = copy.deepcopy(scaler)
    delayed = {v for block in clone.blocks[p.INITIAL :] for v in block.parameters()}
    if any(v in other.state for v in delayed):
        raise ValueError("Delayed blocks already have moments")
    for group in list(other.param_groups):
        new = [v for v in group["params"] if v in delayed]
        group["params"] = [v for v in group["params"] if v not in delayed]
        other.add_param_group(dict(group, params=new, new_block=True))
    return clone, other, amp


def segment(state, arm, batches, valid, begin, end):
    model, opt, scaler = state
    depth = p.INITIAL if arm in ("prefix", "four") else p.DEPTH
    curve = []
    overflows = 0
    torch.cuda.synchronize()
    start = clock()
    for i in range(begin, end):
        factor = multiplier(i + 1 - begin) if arm == "ramp" else 1.0
        _, retries = update(
            model, opt, scaler, batches[i], depth, i + 1, TOTAL, new_factor=factor
        )
        overflows += retries
        if (i + 1) % p.EVERY == 0:
            s = score(model, valid)
            point = dict(step=i + 1, elapsed_s=clock() - start, **s)
            curve.append(point)
            print(
                arm, i + 1, round(s["bpb"], 6), round(point["elapsed_s"], 2), flush=True
            )
    opt.zero_grad(set_to_none=True)
    for name, param in model.named_parameters():
        late = name.startswith("blocks.") and int(name.split(".")[1]) >= p.INITIAL
        expected = (0 if depth == p.INITIAL else end - begin) if late else end
        count = int(opt.state[param]["step"].item()) if param in opt.state else 0
        if count != expected:
            raise ValueError(f"Unexpected optimizer counter for {name}")
    if depth == p.INITIAL:
        neutral(model, batches[0, :2, :-1])
    elif any(
        not b.down.weight.count_nonzero().item() for b in model.blocks[p.INITIAL :]
    ):
        raise ValueError("Inactive residual branch")
    return dict(curve=curve, overflows=overflows, final=fingerprint(model))


def run(data, out, download):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    arrays, _ = larger(data, download)
    rows = arrays["train"]
    shuffled = rows[batch_order(SEED, len(rows))]
    batches = torch.tensor(shuffled, device="cuda", dtype=torch.long).view(
        TOTAL, p.BATCH, 129
    )
    valid = torch.tensor(arrays["valid"], device="cuda", dtype=torch.long)
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    torch.manual_seed(SEED)
    model = StreamLM().cuda()
    root = Path(__file__).parent
    sources = (
        "depth_fork.py",
        "fork_protocol.md",
        "stream_plan.py",
        "stream_model.py",
        "stream_bench.py",
        "depth_data.py",
        "stream_data.py",
    )
    m = dict(
        seed=SEED,
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        order=ORDER,
        initial=fingerprint(model),
        batches=sha(shuffled.tobytes()),
        valid=sha(arrays["valid"].tobytes()),
        sources={name: sha((root / name).read_bytes()) for name in sources},
    )
    save(out / "manifest.json", m)
    print(m["hardware"], SEED, ORDER, flush=True)
    state = (
        model,
        optimizer(model),
        torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=4096),
    )
    prefix = segment(state, "prefix", batches, valid, 0, SWITCH)
    prefix["state"] = state_hash(*state)
    save(out / "runs/prefix.json", prefix)
    for arm in ORDER:
        copy_state = branch(*state)
        initial = fingerprint(copy_state[0])
        moments = state_hash(*copy_state)
        s = score(copy_state[0], valid)
        if (
            initial != prefix["final"]
            or moments != prefix["state"]
            or any(s[k] != prefix["curve"][-1][k] for k in s)
        ):
            raise ValueError("Different fork state")
        record = segment(copy_state, arm, batches, valid, SWITCH, TOTAL)
        record.update(initial=initial, state=moments, start=s)
        save(out / "runs" / f"{arm}.json", record)
        del copy_state
    if fingerprint(model) != prefix["final"] or state_hash(*state) != prefix["state"]:
        raise ValueError("Prefix mutated")
    print("Verified all three branches", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    run(args.data, args.out, args.download)
