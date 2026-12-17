"""One-pass paired depth-growth benchmark for PyTorch and CUDA."""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
from torch.nn import functional as F

import stream_plan as plan
from stream_data import sha, stream
from stream_model import StreamLM


def save(p, doc):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    temp.replace(p)


def rate(step, total=plan.STEPS):
    if step <= 128:
        return plan.PEAK * step / 128
    return plan.PEAK * (0.55 + 0.45 * math.cos(math.pi * (step - 128) / (total - 128)))


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def batch_order(seed, n):
    return np.random.default_rng(seed).permutation(n)


def optimizer(m):
    groups = [
        dict(
            params=[p for p in m.parameters() if (p.ndim >= 2) == decay],
            weight_decay=0.1 if decay else 0.0,
        )
        for decay in (True, False)
    ]
    return torch.optim.AdamW(
        groups, lr=rate(1), betas=(0.9, 0.95), eps=1e-8, fused=True
    )


@torch.no_grad()
def score(m, data):
    n = len(data) * 128
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.zeros((), device="cuda")
        correct = torch.zeros((), device="cuda", dtype=torch.long)
        for rows in data.split(32):
            z = m(rows[:, :-1])
            y = rows[:, 1:]
            loss += F.cross_entropy(z.flatten(0, 1), y.reshape(-1), reduction="sum")
            correct += (z.argmax(-1) == y).sum()
    bpb = loss.item() / (n * math.log(2))
    if not math.isfinite(bpb):
        raise FloatingPointError("Invalid evaluation")
    return dict(bpb=bpb, accuracy=correct.item() / n, tokens=n)


@torch.no_grad()
def neutral(m, x):
    with torch.autocast("cuda", dtype=torch.float16):
        short = m(x, plan.INITIAL)
        full = m(x)
    gap = (short - full).abs().max().item()
    if gap != 0:
        raise ValueError(f"Transfer changed predictions by {gap}")
    return gap


def update(
    m, opt, scaler, rows, depth, step, total=plan.STEPS, *, new_factor=1.0, base_lr=None
):
    lr = rate(step, total) if base_lr is None else base_lr
    for group in opt.param_groups:
        group["lr"] = lr * (new_factor if group.get("new_block") else 1.0)
    for retry in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            z = m(rows[:, :-1], depth)
            loss = F.cross_entropy(z.flatten(0, 1), rows[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        previous = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= previous:
            values = loss.item(), norm.item()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError("Nonfinite update")
            return values[0], retry
    raise FloatingPointError("Repeated gradient overflow")


def fit(train, valid, seed, arm, warmup=False, *, total=plan.STEPS):
    if (
        arm not in ("full", "grow", "four")
        or total <= 128
        or len(train) != total * plan.BATCH
    ):
        raise ValueError("Unexpected arm or window count")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    torch.manual_seed(seed)
    m = StreamLM()
    initial = fingerprint(m)
    m.cuda()
    opt = optimizer(m)
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=4096)
    shuffled = train[batch_order(seed, len(train))]
    order = sha(shuffled.tobytes())
    batches = torch.tensor(shuffled, device="cuda", dtype=torch.long).view(
        -1, plan.BATCH, 129
    )
    valid = torch.tensor(valid, device="cuda", dtype=torch.long)
    probe = batches[0, :2, :-1]
    gap = neutral(m, probe)
    setup = clock() - start
    curve = []
    losses = []
    overflows = 0
    validation_s = 0.0
    handoff = None

    def measure(step):
        nonlocal validation_s
        torch.cuda.synchronize()
        mark = clock()
        metrics = score(m, valid)
        torch.cuda.synchronize()
        validation_s += clock() - mark
        point = dict(step=step, elapsed_s=clock() - start, **metrics)
        curve.append(point)
        if not warmup and step % 512 == 0:
            print(
                seed,
                arm,
                step,
                round(metrics["bpb"], 5),
                round(point["elapsed_s"], 2),
                flush=True,
            )

    measure(0)
    steps = 4 if warmup else total
    switch = (
        (2 if warmup else total * plan.SWITCH // plan.STEPS) if arm == "grow" else 0
    )
    if arm == "four":
        switch = steps
    for i in range(steps):
        if i and i == switch:
            handoff = neutral(m, probe)
        depth = plan.INITIAL if i < switch else plan.DEPTH
        loss, retry = update(m, opt, scaler, batches[i], depth, i + 1, total)
        overflows += retry
        losses.append(loss)
        if (i + 1) % plan.EVERY == 0 or i + 1 == steps:
            measure(i + 1)
    elapsed = clock() - start
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    states = [
        int(opt.state[p]["step"].item()) if p in opt.state else 0
        for p in m.parameters()
    ]
    if min(states) != steps - switch or max(states) != steps:
        raise ValueError("Unexpected optimizer steps")
    if arm == "four":
        if any(
            param in opt.state
            for block in m.blocks[plan.INITIAL :]
            for param in block.parameters()
        ):
            raise ValueError("An inactive block was updated")
        neutral(m, probe)
    elif min(b.down.weight.abs().max().item() for b in m.blocks[plan.INITIAL :]) <= 0:
        raise ValueError("A delayed layer failed to learn")
    return m, dict(
        seed=seed,
        arm=arm,
        parameters=sum(p.numel() for p in m.parameters()),
        initial=initial,
        order=order,
        initial_gap=gap,
        transfer_gap=handoff,
        short_steps=switch,
        steps=steps,
        optimizer_steps=[min(states), max(states)],
        overflows=overflows,
        elapsed_s=elapsed,
        setup_s=setup,
        validation_s=validation_s,
        peak_bytes=allocated,
        reserved_bytes=reserved,
        curve=curve,
        train_nll=losses,
        final=fingerprint(m),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    root = Path(__file__).parent
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    print("Device", torch.cuda.get_device_name(), torch.__version__, flush=True)
    data, files = stream(args.data, args.download)
    meta = dict(
        hardware=torch.cuda.get_device_name(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        omp=os.getenv("OMP_NUM_THREADS"),
        orders=plan.ORDERS,
        files=files,
        data={k: sha(x.tobytes()) for k, x in data.items()},
        sources={
            p.name: sha(p.read_bytes())
            for p in root.glob("stream_*")
            if p.is_file() and p.suffix in (".py", ".md")
        },
    )
    save(out / "manifest.json", meta)
    print("Warming up", flush=True)
    for arm in ("full", "grow"):
        fit(data["train"], data["valid"][:32], 339, arm, True)
    for seed, arms in plan.ORDERS.items():
        seen = set()
        for arm in arms:
            m, r = fit(data["train"], data["valid"], int(seed), arm)
            start = r["curve"][0]
            seen.add((r["initial"], r["order"], start["bpb"], start["accuracy"]))
            if len(seen) != 1:
                raise ValueError("Unmatched starts or batches")
            for k in ("test", "transfer"):
                r[k] = score(m, torch.tensor(data[k], device="cuda", dtype=torch.long))
            del m
            # Keep full-precision checkpoints on the grid and compress the
            # separate training trace for portable JSON logs.
            r["train_nll"] = [round(x, 6) for x in r["train_nll"]]
            save(out / "runs" / f"{seed}-{arm}.json", r)
            print("Finished", seed, arm, "retries", r["overflows"], flush=True)


if __name__ == "__main__":
    main()
