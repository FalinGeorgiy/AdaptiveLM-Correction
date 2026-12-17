"""One CUDA development pair. No access to any local evaluation binaries."""

import argparse
import gc
import json
import math
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
from torch.nn import functional as F

import small_plan as p
from small_data import EXPECTED, inputs
from stream_bench import fingerprint
from stream_model import StreamLM


def emit(kind, **row):
    print(
        "SMALL",
        json.dumps(dict(kind=kind, **row), allow_nan=False, separators=(",", ":")),
        flush=True,
    )


def sync():
    torch.cuda.synchronize()
    return clock()


def model():
    torch.manual_seed(p.SEED)
    net = StreamLM(p.WIDTH, p.DEPTH, p.SHORT)
    with torch.no_grad():
        for block in net.blocks[: p.SHORT]:
            block.down.weight.mul_(0.5)
            block.out.weight.mul_(0.5)
    return net


def optimizer(net, arm=None):
    if arm in p.LOCAL:
        groups = {}
        for name, param in net.named_parameters():
            start = (
                p.STEPS - p.count(arm, int(name.split(".")[1]))
                if name.startswith("blocks.")
                else 0
            )
            groups.setdefault(start, []).append(param)
        params = [dict(params=items, start=k) for k, items in groups.items()]
    else:
        params = net.parameters()
    return torch.optim.AdamW(
        params, lr=p.PEAK, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )


def update(net, opt, rows, depth, step):
    for group in opt.param_groups:
        group["lr"] = p.local_rate(step, group.get("start", 0))
    return batch_step(net, opt, rows, depth)


def batch_step(net, opt, rows, depth):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(rows[:, :-1], depth)
        loss = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].reshape(-1))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return loss.detach() + 0.0 * norm


@torch.no_grad()
def score(net, signal, depth):
    nll, correct = 0.0, 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for rows in signal.split(p.BATCH):
            x, y = rows[:, :-1], rows[:, 1:]
            z = net(x, depth)
            nll += F.cross_entropy(z.flatten(0, 1), y.reshape(-1), reduction="sum")
            correct += (z.argmax(-1) == y).sum()
    n = len(signal) * 128
    return dict(bpb=nll.item() / (n * math.log(2)), accuracy=correct.item() / n)


def checkpoint(net, signal, depth, metrics, out):
    digest = fingerprint(net)
    temp = out.with_suffix(".tmp")
    torch.save(net.state_dict(), temp)
    temp.replace(out)
    copy = model()
    copy.load_state_dict(torch.load(out, weights_only=True, map_location="cpu"))
    if fingerprint(copy) != digest or score(copy.cuda(), signal, depth) != metrics:
        raise ValueError("Checkpoint verification failed")
    return digest


def fit(arm, batches, signal, out):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    depth = p.active(arm, 1)
    net = model()
    initial = fingerprint(net)
    net.cuda()
    opt = optimizer(net, arm)
    backend = None
    if arm in p.BACKENDS:
        from small_replay import FullSteps

        backend = FullSteps(net, opt, arm == "graph")
    probe = batches[0, :2, :-1]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        if not torch.equal(net(probe, p.SHORT), net(probe)):
            raise ValueError("Unequal starting functions")
    emit(
        "start",
        arm=arm,
        initial=initial,
        parameters=sum(v.numel() for v in net.parameters()),
    )
    total = 0.0
    hit = None
    for i, batch in enumerate(batches, 1):
        target = p.active(arm, i)
        if target != depth:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if not torch.equal(net(probe, depth), net(probe, target)):
                    raise ValueError("Non-neutral transfer")
            depth = target
        total += backend(batch, i) if backend else update(net, opt, batch, depth, i)
        if i % p.CHECK:
            continue
        train = total.item() / p.CHECK
        total = 0.0
        metrics = score(net, signal, depth)
        row = dict(
            arm=arm, step=i, depth=depth, train=train, elapsed=sync() - start, **metrics
        )
        if hit is None and (arm in p.DEPTHS or depth == p.DEPTH) and p.reached(metrics):
            row["checkpoint"] = checkpoint(
                net, signal, depth, metrics, out / (arm + "-target.pt")
            )
            row["ready"] = sync() - start
            hit = i
        emit("point", **row)
    for name, param in net.named_parameters():
        expected = (
            p.count(arm, int(name.split(".")[1]))
            if name.startswith("blocks.")
            else p.STEPS
        )
        actual = int(opt.state[param]["step"].item()) if param in opt.state else 0
        if actual != expected:
            raise ValueError("Wrong optimizer counter")
    if any(
        not block.out.weight.count_nonzero().item()
        for block in net.blocks[p.SHORT : depth]
    ):
        raise ValueError("Upper block stayed inactive")
    digest = checkpoint(net, signal, depth, metrics, out / (arm + "-end.pt"))
    emit(
        "end",
        arm=arm,
        final=digest,
        total=sync() - start,
        hit=hit,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    return initial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--middle", action="store_true")
    group.add_argument("--growth", action="store_true")
    group.add_argument("--local-rates", action="store_true")
    group.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 required")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    emit(
        "config",
        seed=p.SEED,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        steps=p.STEPS,
        batch=p.BATCH,
        width=p.WIDTH,
        depth=p.DEPTH,
    )
    start = clock()
    arrays = inputs(args.data, args.download)
    batches = torch.tensor(arrays["train"], device="cuda", dtype=torch.long).view(
        p.STEPS, p.BATCH, 129
    )
    signal = torch.tensor(arrays["signal"], device="cuda", dtype=torch.long)
    del arrays
    dummy = model().cuda()
    opt = optimizer(dummy)
    for i, depth in enumerate((p.SHORT, p.DEPTH) * 2, 1):
        update(dummy, opt, batches[i - 1], depth, i)
        score(dummy, signal, depth)
    del dummy, opt
    emit("data", hashes=EXPECTED, setup=sync() - start)
    arms = (
        p.LOCAL
        if args.local_rates
        else p.GROWTH
        if args.growth
        else p.MIDDLE
        if args.middle
        else p.ARMS
    )
    if args.graphs:
        with torch.cuda.stream(torch.cuda.Stream()):
            hashes = [fit(arm, batches, signal, args.out) for arm in p.BACKENDS]
    else:
        hashes = [fit(arm, batches, signal, args.out) for arm in arms]
    if len(set(hashes)) != 1:
        raise ValueError("Mismatched initializations")
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    main()
