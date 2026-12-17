"""Isolate repeatability before and after the first CUDA graph capture at 303M."""

import copy
import gc
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

import small_plan as p
from replay_steps import ActiveGraph
from small_data import inputs
from stream_bench import fingerprint
from stream_model import StreamLM

SEED = 782903
STREAM = "9df71e42a24c54bbe3fbc0502e5eb089201a69d2830dcda0ec210d1288ccac6c"
ORDER = ("eager", "graph", "graph", "eager")


def emit(*values):
    print("A", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def isolated(dim):
    """Repeat one forward and VJP at the actual QKV strides without any optimizer."""
    torch.manual_seed(SEED)
    qkv = torch.randn(
        8, 128, 3, 4, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    grad = torch.randn(8, 128, 4, dim, device="cuda", dtype=torch.bfloat16).transpose(
        1, 2
    )
    same, peak = [], []
    for i in range(5):
        q, k, v = qkv.permute(0, 2, 3, 1, 4).unbind(1)
        out = scaled_dot_product_attention(q, k, v, is_causal=True)
        (dx,) = torch.autograd.grad(out, qkv, grad)
        if i == 0:
            baseline = out.detach(), dx
            kernel = type(out.grad_fn).__name__
        else:
            same.append([torch.equal(out, baseline[0]), torch.equal(dx, baseline[1])])
            peak.append((dx.float() - baseline[1].float()).abs().max().item())
    emit("attention", dim, kernel, same, peak)


def state(net, opt):
    return [
        t.detach()
        for v in net.parameters()
        for t in (v, opt.state[v]["exp_avg"], opt.state[v]["exp_avg_sq"])
    ]


def fit(base, backend, batches, reference):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    net = copy.deepcopy(base).cuda()
    opt = torch.optim.AdamW(
        net.parameters(), lr=p.PEAK, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    steps = ActiveGraph(net, opt, backend == "graph")
    r = dict(arm=backend, initial=fingerprint(net), loss=[], checks=[])
    rng = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()
    for i, batch in enumerate(batches, 1):
        loss = steps(batch, i, 24)
        r["loss"].append(loss.item())
        if backend == "graph" and i > 8 and not torch.equal(batch, steps.static):
            raise ValueError("Stale batch")
        if (
            steps.rates[0][0].item()
            != torch.tensor(p.rate(i), dtype=torch.float32).item()
        ):
            raise ValueError("Stale rate")
        if i in (1, 8, 9, 48):
            if any(int(opt.state[v]["step"].item()) != i for v in net.parameters()):
                raise ValueError("Adam counter mismatch")
            current = state(net, opt)
            if i not in reference:
                reference[i] = [x.clone() for x in current]
            equal = [
                torch.equal(x, y) for x, y in zip(current, reference[i], strict=True)
            ]
            r["checks"].append(
                [i, *[sum(not val for val in equal[k::3]) for k in range(3)]]
            )
        if i in (8, 48):
            r[f"step{i}"] = fingerprint(net)
    r["rng"] = [
        torch.equal(cpu, torch.get_rng_state()),
        torch.equal(rng, torch.cuda.get_rng_state()),
    ]
    r["captures"] = steps.captures
    if steps.captures != int(backend == "graph"):
        raise ValueError("Capture count")
    emit("trial", r)


def run(mode):
    if mode not in ("default", "math", "deterministic"):
        raise ValueError(mode)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(mode == "deterministic")
    p.BATCH, p.PEAK = 8, 0.0003
    ctx = sdpa_kernel(SDPBackend.MATH) if mode == "math" else nullcontext()
    arr = inputs(Path("corpus"), True)["train"].reshape(-1, 8, 129)
    arr = arr[np.random.default_rng(SEED).permutation(len(arr))[:192]]
    if hashlib.sha256(arr).hexdigest() != STREAM:
        raise ValueError("Unexpected stream")
    batches = torch.tensor(arr[:48], device="cuda", dtype=torch.long)
    torch.manual_seed(SEED)
    base = StreamLM(1024, 24, 4)
    torch.cuda.synchronize()
    emit(
        "config",
        mode,
        SEED,
        STREAM,
        str(torch.__version__),
        torch.cuda.get_device_name(),
    )
    with ctx, torch.cuda.stream(torch.cuda.Stream()):
        for dim in (24, 192, 256, 512):
            isolated(dim)
        reference = {}
        for backend in ORDER:
            fit(base, backend, batches, reference)
    emit("done", mode)


if __name__ == "__main__":
    run(sys.argv[1])
