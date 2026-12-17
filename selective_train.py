"""Matched CUDA graphs with a shared AdamW, device LR, data stream and initial state."""

import copy
import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import selective_plan as plan
import small_plan as p
from replay_steps import ActiveGraph
from small_data import inputs
from small_train import model, optimizer, score, sync
from stream_bench import fingerprint


def emit(*values):
    print("U", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def freeze_prefix(net):
    net.pos.requires_grad_(False)
    net.embed.requires_grad_(False)
    for block in net.blocks[:10]:
        block.requires_grad_(False)


class Routes:
    """Capture each route separately. Share model, AdamW buffers and device LR."""

    def __init__(self, net, opt):
        self.base = ActiveGraph(net, opt)
        self.paths = {}

    def update(self, batch, step, key):
        depth, frozen = key
        if key not in self.paths:
            if frozen:
                self.base.opt.zero_grad(set_to_none=True)
                freeze_prefix(self.base.net)
            self.paths[key] = copy.copy(self.base)
        return self.paths[key](batch, step, depth)


def verify(net, opt, arm, n):
    expected = plan.counts(arm, n)
    for name, v in net.named_parameters():
        idx = 13
        if name.startswith("blocks."):
            idx = int(name.split(".")[1]) + 1
        elif name == "pos" or name.startswith("embed."):
            idx = 0
        actual = int(opt.state[v]["step"].item()) if v in opt.state else 0
        if actual != expected[idx]:
            raise ValueError(f"Bad AdamW step for {name}: {actual} vs {expected[idx]}")
    return expected


def checkpoint(net, signal, d, metrics, evaluate):
    digest = fingerprint(net)
    file = Path("scratch.pt")
    torch.save(net.state_dict(), file)
    # Force replacement of the actual parameters before validating the reload.
    with torch.no_grad():
        for v in net.parameters():
            v.zero_()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    if fingerprint(net) != digest or evaluate(net, signal, d) != metrics:
        raise ValueError("Unverified checkpoint")
    file.unlink()
    return digest


def fit(arm, base, batches, signal, evaluate):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    net = copy.deepcopy(base).cuda()
    initial = fingerprint(net)
    opt = optimizer(net)
    routes = Routes(net, opt)
    d = plan.evaluation_depth(arm)
    emit("start", arm, initial, sync() - start)
    total = 0.0
    seen = {}
    for begin in range(0, p.STEPS, p.CHECK):
        loss = 0.0
        mark = sync()
        for i in range(begin + 1, begin + p.CHECK + 1):
            key = plan.phase(arm, i, p.STEPS)
            seen[key] = seen.get(key, 0) + 1
            loss += routes.update(batches[i - 1], i, key)
        total += sync() - mark
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite loss")
        metrics = evaluate(net, signal, d)
        emit(
            "point",
            arm,
            i,
            d,
            metrics["bpb"],
            metrics["accuracy"],
            total,
            sync() - start,
        )
    counters = verify(net, opt, arm, p.STEPS)
    traces = [[k[0], k[1], seen[k], r.captures] for k, r in routes.paths.items()]
    peak = torch.cuda.max_memory_allocated()
    del routes, opt
    fit_seconds = sync() - start
    final = checkpoint(net, signal, d, metrics, evaluate)
    emit("end", arm, final, fit_seconds, sync() - start, peak, counters, traces)


def run(size, seed):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p.SEED = seed
    p.WIDTH, heads, vocab, p.BATCH, p.STEPS, p.CHECK, p.PEAK = plan.SIZES[size]
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(-1, p.BATCH, 129)
    arr = arr[np.random.default_rng(seed).permutation(len(arr))[: p.STEPS]]
    validation = data["signal"]
    if size == "tokens":
        from selective_tokens import prepare

        base, arr, validation, evaluate, extra = prepare(arr, validation, data["train"])
    else:
        base = model()
        evaluate = score
        extra = [p.STEPS * p.BATCH * 128, len(validation) * 128]
    batches = torch.tensor(arr, device="cuda", dtype=torch.long)
    signal = torch.tensor(validation, device="cuda", dtype=torch.long)
    emit(
        "config",
        size,
        seed,
        hashlib.sha256(arr).hexdigest(),
        hashlib.sha256(validation).hexdigest(),
        sum(v.numel() for v in base.parameters()),
        extra,
        torch.cuda.get_device_name(),
        str(torch.__version__),
        torch.version.cuda,
        np.__version__,
    )
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        net = copy.deepcopy(base).cuda()
        runner = ActiveGraph(net, optimizer(net))
        for i in range(1, 11):
            runner(batches[i - 1], i, 12)
        evaluate(net, signal, 12)
        sync()
        del runner, net
        for arm in plan.order(seed):
            fit(arm, base, batches, signal, evaluate)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
