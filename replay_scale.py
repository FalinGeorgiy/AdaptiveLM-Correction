"""Short, matched byte-stream execution study. No synthetic data or test evaluation."""

import copy
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

import small_plan as p
from replay_steps import ActiveGraph
from small_data import inputs
from small_train import score, sync
from stream_bench import fingerprint
from stream_model import StreamLM

SHAPES = ((96, 12), (768, 16), (1024, 24), (2048, 20))
SEED = 782903
N = 192
BLOCK = 48


def emit(*values):
    print("S", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def fit(base, shape, batches, signal, arm):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    net = copy.deepcopy(base).cuda()
    opt = torch.optim.AdamW(
        net.parameters(), lr=p.PEAK, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    runner = ActiveGraph(net, opt, arm.endswith("graph"))
    grow = arm.startswith("grow")
    initial = fingerprint(net)
    setup = sync() - start
    emit("start", shape, arm, initial, setup)
    elapsed = 0.0
    for block in range(4):
        depth = 4 if grow and block < 2 else shape[1]
        loss = 0.0
        mark = sync()
        if grow and block == 2:
            x = batches[0, :2, :-1]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if not torch.equal(net(x, 4), net(x)):
                    raise ValueError("Non-neutral transfer")
        for j in range(block * BLOCK, (block + 1) * BLOCK):
            loss += runner(batches[j], j + 1, depth)
        segment = sync() - mark
        elapsed += segment
        metrics = score(net, signal, depth)
        emit(
            "point",
            shape,
            arm,
            j + 1,
            depth,
            loss.item() / BLOCK,
            segment,
            metrics["bpb"],
            metrics["accuracy"],
            sync() - start,
        )
    for name, v in net.named_parameters():
        upper = name.startswith("blocks.") and int(name.split(".")[1]) >= 4
        if int(opt.state[v]["step"].item()) != (N // 2 if grow and upper else N):
            raise ValueError("Counter mismatch")
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    captures = runner.captures
    del runner, opt
    fit_seconds = sync() - start
    final = fingerprint(net)
    file = Path("scratch.pt")
    torch.save(net.state_dict(), file)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    if fingerprint(net) != final or score(net, signal, shape[1]) != metrics:
        raise ValueError("Reload mismatch")
    file.unlink()
    emit(
        "end",
        shape,
        arm,
        final,
        elapsed,
        fit_seconds,
        sync() - start,
        peak,
        reserved,
        captures,
    )


def run(large):
    torch.set_num_threads(4)
    p.BATCH = 8
    p.PEAK = 0.0003
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(-1, p.BATCH, 129)
    arr = arr[np.random.default_rng(SEED).permutation(len(arr))[:N]]
    signal = data["signal"][:64]
    emit(
        "config",
        SEED,
        hashlib.sha256(arr).hexdigest(),
        hashlib.sha256(signal).hexdigest(),
        torch.cuda.get_device_name(),
        str(torch.__version__),
        torch.version.cuda,
        np.__version__,
    )
    batches = torch.tensor(arr, device="cuda", dtype=torch.long)
    signal = torch.tensor(signal, device="cuda", dtype=torch.long)
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        # Initialize libraries on a disposable model before the measured arms.
        warm_net = StreamLM(96, 12, 4).cuda()
        warm_opt = torch.optim.AdamW(warm_net.parameters(), fused=True)
        warm = ActiveGraph(warm_net, warm_opt)
        for t in range(1, 11):
            warm(batches[t - 1], t, 12)
        score(warm_net, signal, 12)
        sync()
        del warm, warm_net, warm_opt
        for shape in SHAPES[-1:] if large else SHAPES[:-1]:
            torch.manual_seed(SEED)
            start = sync()
            base = StreamLM(*shape, 4)
            count = sum(v.numel() for v in base.parameters())
            emit("model", shape, count, sync() - start)
            order = ("full-eager", "full-graph", "grow-graph", "grow-eager")
            if SHAPES.index(shape) % 2:
                order = ("full-graph", "full-eager", "grow-eager", "grow-graph")
            for arm in order:
                fit(base, shape, batches, signal, arm)
            del base
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run(sys.argv[1] == "large")
