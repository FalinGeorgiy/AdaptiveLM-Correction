"""Matched 100M token runs with periodic verified exports."""

import copy
import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import gradient_plan as g
import small_plan as p
import tall_plan as t
from gradient_train import coherence, export, hash_state, matches, snapshot, verify
from replay_steps import ActiveGraph
from small_train import optimizer, sync
from tall_data import inputs
from tall_model import Tall


def emit(*values):
    print("T", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def evaluator(byte_count):
    @torch.no_grad()
    def score(net, signal, d):
        nll = correct = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in signal.split(t.BATCH):
                z = net(batch[:, :-1], d)
                y = batch[:, 1:]
                nll += F.cross_entropy(z.flatten(0, 1), y.reshape(-1), reduction="sum")
                correct += (z.argmax(-1) == y).sum()
        return dict(
            bpb=nll.item() / (byte_count * math.log(2)),
            accuracy=correct.item() / (128 * len(signal)),
        )

    return score


def fit(arm, base, sha, batches, signal, evaluate):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    depth, n, k = t.DEPTH, t.N, 2
    d = int(arm) if arm.isdigit() else depth
    begin = sync()
    net = copy.deepcopy(base)
    if not matches(net.state_dict(), base.state_dict()):
        raise ValueError("Unmatched starts")
    if d < depth:
        net.blocks = net.blocks[:d]
    opt = optimizer(net)
    runner = ActiveGraph(net, opt)
    paths = {}
    counts = [0] * depth
    full = tuple(range(depth))
    emit("start", arm, sha, sum(v.numel() for v in net.parameters()), sync() - begin)

    def train(a, b, route):
        if route not in paths:
            paths[route] = copy.copy(runner)
        loss = 0.0
        for step in range(a, b):
            loss += paths[route](batches[step], step + 1, route)
        for i in route:
            counts[i] += b - a
        return loss

    work = 0.0
    for a in range(0, n, t.PERIOD):
        end = a + t.PERIOD
        tick = sync()
        scores = []
        choice = ()
        loss = 0.0
        if arm == "grad":
            prior = snapshot(net, opt)
            loss = train(a, a + t.PULSE, full)
            scores = coherence(net, opt, prior, t.PULSE)
            del prior
            choice = g.select(scores, k)
        for lo, hi, route in t.intervals(arm, a, choice):
            if arm == "grad" and lo == a:
                continue
            loss += train(lo, hi, route)
        work += sync() - tick
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite loss")
        metrics = evaluate(net, signal, d)
        elapsed = sync() - begin
        digest = None
        if end % t.SAVE == 0:
            verify(net, opt, counts, end)
            digest = export(net, signal, d, metrics, evaluate)
        emit(
            "point",
            arm,
            end,
            metrics["bpb"],
            metrics["accuracy"],
            work,
            elapsed,
            sync() - begin,
            digest,
            choice,
            scores,
        )
    caps = [[list(route), path.age, path.captures] for route, path in paths.items()]
    emit("end", arm, counts, caps, torch.cuda.max_memory_allocated(), sync() - begin)


def run(seed):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    p.BATCH, p.STEPS, p.PEAK = t.BATCH, t.N, t.LR
    train, dev, meta = inputs(Path("corpus"), True)
    if (
        meta[0] != t.VOCAB_SHA
        or meta[7] != [532867, 37286, 630956, 36860]
        or meta[8] != 19813
    ):
        raise ValueError("Data mismatch")
    if (
        len(train) != t.BATCH * t.N
        or len(dev) != 1024
        or int(train.max()) >= 4096
        or int(dev.max()) >= 4096
    ):
        raise ValueError("Wrong packed stream")
    rng = np.random.default_rng(seed)
    # Shuffle rows inside each language independently. Each batch stays balanced.
    groups = train.reshape(-1, 2, 32, 129)
    shuffled = np.empty_like(groups)
    for lang in (0, 1):
        pool = groups[:, lang].reshape(-1, 129)
        shuffled[:, lang] = pool[rng.permutation(len(pool))].reshape(-1, 32, 129)
    arr = shuffled.reshape(t.N, t.BATCH, 129)
    net = Tall()
    sha = hash_state(net.state_dict())
    emit(
        "config",
        seed,
        hashlib.sha256(arr).hexdigest(),
        meta,
        sha,
        torch.cuda.get_device_name(),
        str(torch.__version__),
        np.__version__,
    )
    batches = torch.tensor(arr.astype(np.int16), device="cuda", dtype=torch.long)
    signal = torch.tensor(dev.astype(np.int16), device="cuda", dtype=torch.long)
    evaluate = evaluator(meta[4])
    del groups, train, dev, arr, shuffled
    base = net.cuda()
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        tmp = copy.deepcopy(base)
        warm = ActiveGraph(tmp, optimizer(tmp))
        for i in range(10):
            warm(batches[i], i + 1, tuple(range(t.DEPTH)))
        evaluate(tmp, signal, t.DEPTH)
        sync()
        del warm, tmp
        for arm in t.order(seed):
            fit(arm, base, sha, batches, signal, evaluate)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
