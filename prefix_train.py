"""One fixed versus growing depth block per GPU allocation."""

import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import prefix_protocol as plan
import small_plan as p
from replay_steps import ActiveGraph
from small_data import inputs
from small_train import checkpoint, model, optimizer, score, sync
from stream_bench import fingerprint


def emit(*values):
    print("P", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def fit(arm, batches, signal):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    net = model()
    initial = fingerprint(net)
    net.cuda()
    opt = optimizer(net)
    steps = ActiveGraph(net, opt)
    emit("start", arm, initial)
    hit = False
    loss = 0.0
    boundary = None
    for i in range(1, plan.STEPS + 1):
        d = plan.depth(arm, i)
        if arm == plan.GROW and i == plan.AFTER + 1:
            probe = batches[i - 1, :2, :-1]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if not torch.equal(net(probe, 8), net(probe, 12)):
                    raise ValueError("Non-neutral switch")
        loss += steps(batches[i - 1], i, d)
        if i % plan.INTERVAL:
            continue
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite loss")
        loss = 0.0
        if i == plan.AFTER:
            boundary = fingerprint(net)
        m = score(net, signal, d)
        ready = None
        if not hit and plan.meets(arm, i, m["bpb"], m["accuracy"]):
            sha = checkpoint(net, signal, d, m, Path("hit.pt"))
            hit = True
            ready = [sync() - start, sha]
        emit("point", arm, i, d, m["bpb"], m["accuracy"], sync() - start, ready)
    for name, v in net.named_parameters():
        expected = plan.STEPS
        if name.startswith("blocks."):
            n = int(name.split(".")[1])
            if n >= d:
                expected = 0
            elif arm == plan.GROW and n >= 8:
                expected -= plan.AFTER
        count = int(opt.state[v]["step"].item()) if v in opt.state else 0
        if count != expected:
            raise ValueError("Optimizer mismatch")
    sha = checkpoint(net, signal, d, m, Path("final.pt"))
    emit(
        "end",
        arm,
        boundary,
        sha,
        sync() - start,
        steps.captures,
        torch.cuda.max_memory_allocated(),
    )


def run(seed):
    order = plan.order(seed)
    if p.STEPS != plan.STEPS or p.CHECK != plan.INTERVAL or p.BATCH != 64:
        raise ValueError("Plan mismatch")
    torch.set_num_threads(2)
    p.SEED = seed
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(p.STEPS, p.BATCH, 129)[
        np.random.default_rng(seed).permutation(p.STEPS)
    ]
    batches = torch.tensor(arr, device="cuda", dtype=torch.long)
    signal = torch.tensor(data["signal"], device="cuda", dtype=torch.long)
    emit(
        "config",
        seed,
        hashlib.sha256(arr).hexdigest(),
        hashlib.sha256(data["signal"]).hexdigest(),
        torch.cuda.get_device_name(),
        str(torch.__version__),
        torch.version.cuda,
        np.__version__,
    )
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        net = model().cuda()
        runner = ActiveGraph(net, optimizer(net))
        for i in range(1, 11):
            runner(batches[i - 1], i, 12)
        score(net, signal, 12)
        sync()
        del runner, net
        for arm in order:
            fit(arm, batches, signal)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
