"""One pass at three depths. Select using signal data only and seal test until the end."""

import argparse
import gc
import platform
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch

import auto_plan as p
from auto_data import inputs
from stream_bench import fingerprint, neutral, optimizer, save, score, update
from stream_data import sha
from stream_model import StreamLM


def make_optimizer(m):
    opt = optimizer(m)
    late = {param for block in m.blocks[p.SHORT :] for param in block.parameters()}
    for group in list(opt.param_groups):
        new = [param for param in group["params"] if param in late]
        group["params"] = [param for param in group["params"] if param not in late]
        opt.add_param_group(dict(group, params=new, new_block=True))
    return opt


def step(model, opt, scaler, rows, i, switch):
    active = switch is not None and i > switch
    depth = len(model.blocks) if active else p.SHORT
    scale = p.factor(i - switch, depth) if active else 1.0
    return update(
        model,
        opt,
        scaler,
        rows,
        depth,
        i,
        p.STEPS,
        new_factor=scale,
        base_lr=p.base_rate(i),
    )


def device_rows(rows):
    return torch.tensor(rows, dtype=torch.long, device="cuda")


def warmup(data, shape):
    torch.manual_seed(712)
    m = StreamLM(*shape).cuda()
    opt = make_optimizer(m)
    amp = torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=4096)
    for i in range(1, 5):
        step(m, opt, amp, device_rows(data[: p.BATCH]), i, 2)
    score(m, device_rows(data[:32]))


def verify_counts(model, opt, short):
    for name, param in model.named_parameters():
        late = name.startswith("blocks.") and int(name.split(".")[1]) >= p.SHORT
        expected = p.STEPS - short if late else p.STEPS
        actual = int(opt.state[param]["step"].item()) if param in opt.state else 0
        if actual != expected:
            raise ValueError(f"Incorrect update count for {name}")
    if short < p.STEPS and any(
        not b.down.weight.count_nonzero().item() for b in model.blocks[p.SHORT :]
    ):
        raise ValueError("An active block never learned")


def restore(path, shape, expected):
    m = StreamLM(*shape)
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if fingerprint(m) != expected:
        raise ValueError("Checkpoint mismatch")
    return m.cuda().eval()


def fit(arm, shape, data, seed, path):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    torch.manual_seed(seed)
    m = StreamLM(*shape)
    init = fingerprint(m)
    m.cuda()
    opt = make_optimizer(m)
    amp = torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=4096)
    signal, watch = map(device_rows, (data["signal"], data["watch"]))
    batches = device_rows(data["train"]).view(p.STEPS, p.BATCH, 129)
    probe = batches[0, :2, :-1]
    neutral(m, probe)
    curve = []
    switch = 0 if arm == "full" else None
    retries = 0
    segment = 0.0
    for i in range(p.STEPS + 1):
        if i:
            nll, retry = step(m, opt, amp, batches[i - 1], i, switch)
            retries += retry
            segment += nll
        if i % p.CHECK:
            continue
        row = dict(
            step=i,
            signal=score(m, signal),
            watch=score(m, watch),
            train_nll=segment / p.CHECK if i else None,
            active=len(m.blocks) if switch is not None and i > switch else p.SHORT,
        )
        segment = 0.0
        curve.append(row)
        if arm == "auto" and switch is None and i < p.STEPS:
            candidate = p.switch_at(curve)
            if candidate is not None:
                if candidate != i:
                    raise ValueError("Noncausal activation")
                neutral(m, probe)
                switch = i
                print("Enable after", i, flush=True)
        row["elapsed_s"] = clock() - start
        print(
            arm,
            i,
            row["active"],
            round(row["signal"]["bpb"], 5),
            round(row["watch"]["bpb"], 5),
            round(row["elapsed_s"], 1),
            flush=True,
        )
    torch.cuda.synchronize()
    fit_s = clock() - start
    peak = torch.cuda.max_memory_allocated()
    short = p.STEPS if switch is None else switch
    verify_counts(m, opt, short)
    if short == p.STEPS:
        neutral(m, probe)
    final = fingerprint(m)
    torch.save(m.state_dict(), path)
    del m, opt, amp
    torch.cuda.synchronize()
    write_s = clock() - start
    restored = restore(path, shape, final)
    if score(restored, watch) != curve[-1]["watch"]:
        raise ValueError("Reloaded validation mismatch")
    torch.cuda.synchronize()
    return dict(
        arm=arm,
        seed=seed,
        initial=init,
        final=final,
        short=short,
        curve=curve,
        overflows=retries,
        peak=peak,
        fit_s=fit_s,
        write_s=write_s,
        total_s=clock() - start,
        checkpoint_bytes=path.stat().st_size,
        parameters=sum(v.numel() for v in restored.parameters()),
    )


def run(root, download, out, size, seed):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    shape = p.SHAPES[size]
    data, info = inputs(root, download, seed)
    out.mkdir(parents=True, exist_ok=False)
    (out / "runs").mkdir()
    src = Path(__file__).parent
    sources = (
        "auto_train.py",
        "auto_plan.py",
        "auto_data.py",
        "auto_protocol.md",
        "stream_model.py",
        "stream_data.py",
        "stream_bench.py",
        "stream_plan.py",
    )
    order = p.ORDER if size == "114M" else p.ORDER[::-1]
    save(
        out / "manifest.json",
        dict(
            seed=seed,
            size=size,
            shape=shape,
            order=order,
            hardware=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            cuda=torch.version.cuda,
            threads=torch.get_num_threads(),
            sources={k: sha((src / k).read_bytes()) for k in sources},
            **info,
        ),
    )
    print(
        torch.cuda.get_device_name(),
        size,
        seed,
        order,
        info["hashes"]["train"],
        flush=True,
    )
    warmup(data["train"], shape)
    trials = {}
    common = set()
    for arm in order:
        r = fit(arm, shape, data, seed, out / (arm + ".pt"))
        trials[arm] = r
        common.add(
            (
                r["initial"],
                r["curve"][0]["watch"]["bpb"],
                r["curve"][0]["signal"]["bpb"],
            )
        )
        if len(common) != 1:
            raise ValueError("Different starts")
        save(out / "runs" / (arm + ".json"), r)
        print("Reloaded", arm, round(r["total_s"], 2), flush=True)
    test = device_rows(data["test"])
    for arm, r in trials.items():
        m = restore(out / (arm + ".pt"), shape, r["final"])
        r["test"] = score(m, test)
        del m
        save(out / "runs" / (arm + ".json"), r)
        print("Scored", arm, r["test"], flush=True)
    print("All checks passed", size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--size", choices=p.SHAPES, default="114M")
    parser.add_argument("--seed", type=int, default=p.SEED)
    args = parser.parse_args()
    run(args.data, args.download, args.out, args.size, args.seed)
