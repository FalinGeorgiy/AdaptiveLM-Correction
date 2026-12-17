"""Evaluate fixed, scheduled and feedback-driven depth under CUDA graph replay."""

import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import capacity_data
import small_plan as p
from replay_steps import ActiveGraph
from small_controller import NEXT, Branches
from small_data import inputs
from small_switch import TUNE_SHA, decide
from small_train import checkpoint, model, optimizer, score, sync
from stream_bench import fingerprint

SEEDS = (782903, 468701, 953021)
ARMS = (
    "graph",
    "staged",
    "auto",
    "late",
    "renew",
    "early",
    "fork",
    "four",
    "six",
    "eight",
)


def order(seed):
    i = SEEDS.index(seed)
    return (ARMS, ARMS[::-1], ARMS[4:] + ARMS[:4])[i]


class ReplayBranch(Branches):
    def __init__(self, net, opt, batches, signal, cursor, depth):
        self.net, self.opt = net, opt
        self.batches, self.signal = batches, signal
        self.cursor, self.depth = cursor, depth
        self.probe_captures = 0

    def restore(self, state):
        super().restore(state)
        self.runner = ActiveGraph(self.net, self.opt)

    def advance(self, depth, count):
        if depth != self.depth:
            neutral(self.net, self.batches[self.cursor, :2, :-1], self.depth, depth)
        self.depth = depth
        loss = 0.0
        for _ in range(count):
            loss += self.runner(self.batches[self.cursor], self.cursor + 1, depth)
            self.cursor += 1
        self.probe_captures += self.runner.captures
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite probe")


@torch.no_grad()
def neutral(net, x, a, b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not torch.equal(net(x, a), net(x, b)):
            raise ValueError("Non-neutral transfer")


def emit(*values):
    print("R", json.dumps(values, separators=(",", ":"), allow_nan=False), flush=True)


def fit(arm, batches, signal):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    net = model()
    initial = fingerprint(net)
    net.cuda()
    opt = optimizer(net, arm)
    runner = ActiveGraph(net, opt)
    feedback = arm in ("auto", "fork")
    depth = 4 if feedback else p.active(arm, 1)
    probe = batches[0, :2, :-1]
    neutral(net, probe, 4, 12)
    if arm == "auto":
        tune = capacity_data.data(Path("corpus"))[0]["tune"]
        if hashlib.sha256(tune).hexdigest() != TUNE_SHA:
            raise ValueError("Controller inputs")
        tune = torch.tensor(tune, device="cuda", dtype=torch.long)
    emit("start", arm, initial)
    hit = None
    curve = []
    counts = [0] * 12
    i = 0
    target = depth
    captured = 0
    loss = 0.0
    while i < p.STEPS:
        if arm == "fork" and i in (2048, 3072, 4096) and depth in NEXT:
            branch = ReplayBranch(net, opt, batches, signal, i, depth)
            captured += runner.captures
            del runner
            info = branch.fork(offline=False, reverse=i == 3072)
            runner = branch.runner
            target = branch.depth
            emit(
                "probe",
                i,
                depth,
                target,
                info["executed"],
                info["retained"],
                info["total"],
                info["probes"],
            )
            captured += branch.probe_captures
            depth = target
            counts[:depth] = [n + info["retained"] for n in counts[:depth]]
            i = branch.cursor
            del branch
        if not feedback:
            target = p.active(arm, i + 1)
        if target != depth:
            neutral(net, probe, depth, target)
            depth = target
        loss += runner(batches[i], i + 1, depth)
        i += 1
        for j in range(depth):
            counts[j] += 1
        if i % p.CHECK:
            continue
        if not math.isfinite(loss.item()):
            raise ValueError("Invalid training loss")
        loss = 0.0
        if arm == "auto" and depth == 4:
            curve.append(score(net, tune, depth)["bpb"])
            if decide(arm, i, curve):
                target = 12
        val = score(net, signal, depth)
        ready = None
        if hit is None and (depth == 12 or arm in p.DEPTHS) and p.reached(val):
            hit = i
            digest = checkpoint(net, signal, depth, val, Path(arm + "-hit.pt"))
            ready = [sync() - start, digest]
        emit("point", arm, i, depth, val["bpb"], val["accuracy"], sync() - start, ready)
    for name, param in net.named_parameters():
        expected = (
            counts[int(name.split(".")[1])] if name.startswith("blocks.") else p.STEPS
        )
        actual = int(opt.state[param]["step"].item()) if param in opt.state else 0
        if actual != expected:
            raise ValueError("Optimizer counters")
    digest = checkpoint(net, signal, depth, val, Path(arm + ".pt"))
    emit(
        "end",
        arm,
        digest,
        sync() - start,
        counts,
        captured + runner.captures,
        curve,
        torch.cuda.max_memory_allocated(),
    )


def run(seed):
    torch.set_num_threads(2)
    p.SEED = seed
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(p.STEPS, p.BATCH, 129)[
        np.random.default_rng(seed).permutation(p.STEPS)
    ]
    batches = torch.tensor(arr, device="cuda", dtype=torch.long)
    signal = torch.tensor(data["signal"], device="cuda", dtype=torch.long)
    emit(
        "seed",
        seed,
        hashlib.sha256(arr).hexdigest(),
        torch.cuda.get_device_name(),
        str(torch.__version__),
        torch.version.cuda,
        np.__version__,
    )
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in order(seed):
            fit(arm, batches, signal)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
