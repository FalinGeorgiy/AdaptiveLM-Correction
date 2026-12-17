"""Top-one token routing into tile-packed experts, with no dropped tokens."""

import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import moe_schedule as m
import selective_plan as plan
import small_plan as p
from selective_train import Routes, checkpoint, verify
from small_data import inputs
from small_train import model, optimizer, score, sync
from stream_bench import fingerprint

TILE = 32


def layout(ids):
    """Make a unique slot for each token, preserving order within an expert."""
    n = ids.numel()
    if n % TILE:
        raise ValueError("A whole number of tiles is required")
    seq = torch.arange(n, device=ids.device)
    ranks = torch.zeros_like(ids).scatter_(0, ids.argsort(stable=True), seq)
    counts = (ids[:, None] == torch.arange(4, device=ids.device)).sum(0)
    tiles = (counts + TILE - 1) // TILE
    gap = tiles * TILE - counts
    positions = ranks + (gap.cumsum(0) - gap).index_select(0, ids)
    tile = torch.arange(n // TILE + 4, device=ids.device)
    group = (tile[:, None] >= tiles.cumsum(0)).sum(1)
    group = torch.where(group == 4, ids[0], group)
    return counts, positions, group


class Pack(torch.autograd.Function):
    """The layout is injective, so the adjoint is a gather, with no reduction."""

    @staticmethod
    def forward(ctx, x, positions, rows):
        ctx.save_for_backward(positions)
        return x.new_zeros(rows, x.shape[1]).index_copy_(0, positions, x)

    @staticmethod
    def backward(ctx, grad):
        (positions,) = ctx.saved_tensors
        return grad.index_select(0, positions), None, None


class Unpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, positions):
        ctx.save_for_backward(positions)
        ctx.rows = x.shape[0]
        return x.index_select(0, positions)

    @staticmethod
    def backward(ctx, grad):
        (positions,) = ctx.saved_tensors
        return grad.new_zeros(ctx.rows, grad.shape[1]).index_copy_(
            0, positions, grad
        ), None


class TileWeights(torch.autograd.Function):
    """Reduce duplicate tile gradients to four experts in a fixed-size matmul."""

    @staticmethod
    def forward(ctx, weights, group):
        ctx.save_for_backward(group)
        ctx.shape = weights.shape
        return weights.index_select(0, group)

    @staticmethod
    def backward(ctx, grad):
        (group,) = ctx.saved_tensors
        mask = torch.arange(ctx.shape[0], device=group.device)[:, None] == group
        with torch.autocast(device_type=grad.device.type, enabled=False):
            summed = mask.to(grad.dtype) @ grad.flatten(1)
        return summed.reshape(ctx.shape), None


class Mixture(nn.Module):
    def __init__(self, block):
        super().__init__()
        w = block.up.in_features
        self.shared_up = nn.Linear(w, 3 * w)
        self.shared_down = nn.Linear(3 * w, w)
        self.router = nn.Linear(w, 4, bias=False)
        self.up = nn.Parameter(torch.empty(4, w, w))
        self.down = nn.Parameter(torch.empty(4, w, w))
        self.register_buffer("load", torch.zeros(4, dtype=torch.long), persistent=False)
        with torch.no_grad():
            self.shared_up.weight.copy_(block.up.weight[: 3 * w])
            self.shared_up.bias.copy_(block.up.bias[: 3 * w])
            self.shared_down.weight.copy_(block.down.weight[:, : 3 * w])
            self.shared_down.bias.copy_(block.down.bias)
            self.up.normal_(std=0.02)
            self.down.copy_(block.down.weight[:, 3 * w :].T.expand_as(self.down))
            self.router.weight.normal_(std=0.02)

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        prob = self.router(flat).float().softmax(-1)
        ids = prob.argmax(-1)
        chosen = ids[:, None] == torch.arange(4, device=ids.device)
        confidence = (prob * chosen).sum(-1)
        counts, positions, group = layout(ids)
        if torch.is_grad_enabled():
            self.load.add_(counts)
        w = flat.shape[1]
        packed = Pack.apply(flat, positions, group.numel() * TILE)
        mid = torch.bmm(packed.reshape(-1, TILE, w), TileWeights.apply(self.up, group))
        out = torch.bmm(F.gelu(mid), TileWeights.apply(self.down, group))
        routed = Unpack.apply(out.reshape(-1, w), positions)
        confidence = confidence[:, None].to(routed.dtype)
        shared = self.shared_down(F.gelu(self.shared_up(flat)))
        return (shared + confidence * routed).view_as(x)


class ExpertBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.norm1, self.norm2 = block.norm1, block.norm2
        self.qkv, self.out = block.qkv, block.out
        self.ff = Mixture(block)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, 4, w // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(self.norm2(x))


def emit(*values):
    print("M", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


def fit(name, base, batches, signal):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    arm = name[1:]
    d = plan.evaluation_depth(arm)
    start = sync()
    net = copy.deepcopy(base).cuda()
    sha = fingerprint(net)
    opt = optimizer(net)
    paths = Routes(net, opt)
    emit("start", name, sha)
    for begin in range(0, m.N, m.CHECK):
        loss = 0.0
        for i in range(begin + 1, begin + m.CHECK + 1):
            loss += paths.update(batches[i - 1], i, plan.phase(arm, i, m.N))
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite loss")
        metrics = score(net, signal, d)
        emit("point", name, i, metrics["bpb"], metrics["accuracy"], sync() - start)
    counts = verify(net, opt, arm, m.N)
    stats = []
    if name.startswith("M"):
        for i, b in enumerate(net.blocks):
            load = b.ff.load.tolist()
            if sum(load) != counts[i + 1] * m.BATCH * 128:
                raise ValueError("Incorrect token count")
            grad = 0.0
            if counts[i + 1]:
                grad = opt.state[b.ff.router.weight]["exp_avg"].norm().item()
            stats.append([load, grad])
    caps = sum(r.captures for r in paths.paths.values())
    peak = torch.cuda.max_memory_allocated()
    del paths, opt
    final = checkpoint(net, signal, d, metrics, score)
    emit("end", name, final, sync() - start, peak, caps, stats)


def run():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    p.BATCH, p.WIDTH, p.STEPS, p.CHECK = m.BATCH, m.WIDTH, m.N, m.CHECK
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(-1, m.BATCH, 129)
    signal = torch.tensor(data["signal"], device="cuda", dtype=torch.long)
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in m.SEEDS:
            p.SEED = seed
            selected = arr[np.random.default_rng(seed).permutation(len(arr))[: m.N]]
            batches = torch.tensor(selected, device="cuda", dtype=torch.long)
            dense = model()
            experts = copy.deepcopy(dense)
            experts.blocks = nn.ModuleList(ExpertBlock(b) for b in experts.blocks)
            sizes = [
                sum(v.numel() for v in net.parameters()) for net in (dense, experts)
            ]
            if sizes != [m.size(k)[0] for k in ("D12", "M12")]:
                raise ValueError("Parameter count")
            emit(
                "config",
                seed,
                hashlib.sha256(selected).hexdigest(),
                torch.cuda.get_device_name(),
                str(torch.__version__),
                sizes,
            )
            if seed == m.SEEDS[0]:
                for base in (dense, experts):
                    net = copy.deepcopy(base).cuda()
                    warm = Routes(net, optimizer(net))
                    for i in range(1, 11):
                        warm.update(batches[i - 1], i, (12, False))
                    score(net, signal, 12)
                    sync()
                    del warm, net
            for name in m.order(seed):
                fit(name, experts if name.startswith("M") else dense, batches, signal)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run()
