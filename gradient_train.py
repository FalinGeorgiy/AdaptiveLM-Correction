"""Select actual Transformer blocks by recent AdamW gradient coherence."""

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
from replay_steps import ActiveGraph
from small_data import inputs
from small_train import optimizer, score, sync
from stream_model import Block, StreamLM


class CodeBlock(Block):
    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, w // 128, 128)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, w))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Routed(StreamLM):
    def forward(self, x, depth=None):
        h = self.embed(x.clamp_min(0)) + self.pos[: x.shape[1]]
        route = (
            range(len(self.blocks) if depth is None else depth)
            if depth is None or isinstance(depth, int)
            else depth
        )
        for j in route:
            h = self.blocks[j](h)
        return self.head(self.norm(h))


class CodeNet(Routed):
    def __init__(self, w, d):
        nn = torch.nn
        nn.Module.__init__(self)
        self.embed = nn.Embedding(4096, w)
        self.pos = nn.Parameter(torch.empty(128, w))
        self.blocks = nn.ModuleList(CodeBlock(w, i >= 4) for i in range(d))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, 4096, bias=False)
        for t in (self.embed.weight, self.pos, self.head.weight):
            nn.init.normal_(t, std=0.02)


def initialize(size):
    w, d, *_ = g.SIZES[size]
    net = Routed(w, d, 4) if size == "pilot" else CodeNet(w, d)
    with torch.no_grad():
        for block in net.blocks[:4]:
            block.down.weight.mul_(0.5)
            block.out.weight.mul_(0.5)
    return net


def emit(*values):
    print("G", json.dumps(values, allow_nan=False, separators=(",", ":")), flush=True)


@torch.no_grad()
def snapshot(net, opt):
    previous = []
    for block in net.blocks:
        states = []
        for w in (block.out.weight, block.down.weight):
            old = opt.state.get(w)
            states.append(
                None if not old else (old["exp_avg"].clone(), old["exp_avg_sq"].sum())
            )
        previous.append(states)
    return previous


@torch.no_grad()
def coherence(net, opt, previous, n):
    b1, b2 = opt.param_groups[0]["betas"]
    result = []
    for block, initial in zip(net.blocks, previous, strict=True):
        first = second = 0.0
        for w, old in zip((block.out.weight, block.down.weight), initial, strict=True):
            state = opt.state[w]
            m, v = state["exp_avg"], state["exp_avg_sq"].sum()
            if old is not None:
                m = m - old[0] * (b1**n)
                v = v - old[1] * (b2**n)
            first = first + m.square().sum()
            second = second + v
        result.append(
            first / (1 - b1**n) ** 2 / (second / (1 - b2**n)).clamp_min(1e-30)
        )
    return torch.stack(result).tolist()


def verify(net, opt, counts, n):
    actual = []
    expected = []
    for name, param in net.named_parameters():
        exp = counts[int(name.split(".")[1])] if name.startswith("blocks.") else n
        if param not in opt.state:
            if exp:
                raise ValueError("Missing state")
        else:
            actual.append(opt.state[param]["step"])
            expected.append(exp)
    if torch.stack(actual).tolist() != expected:
        raise ValueError("AdamW counts")


@torch.no_grad()
def matches(a, b):
    if a.keys() != b.keys():
        return False
    return bool(
        torch.stack(
            [
                (v.view(torch.int32) == b[k].to(v.device).view(torch.int32)).all()
                for k, v in a.items()
            ]
        )
        .all()
        .item()
    )


def hash_state(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(v.cpu().contiguous().numpy())
    return h.hexdigest()


@torch.no_grad()
def export(net, signal, d, metrics, evaluate):
    # Only the deployable prefix is resident here for a fixed-depth model.
    path = Path("result.pt")
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    digest = hash_state(state)
    torch.save(state, path)
    for v in net.parameters():
        v.zero_()
    net.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    )
    if not matches(net.state_dict(), state) or evaluate(net, signal, d) != metrics:
        raise ValueError("Invalid export")
    path.unlink()
    return digest


def fit(size, arm, base, sha, batches, signal, evaluate):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _, depth, _, n, k, *_ = g.SIZES[size]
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
    for a in range(0, n, g.PERIOD):
        end = a + g.PERIOD
        tick = sync()
        scores = []
        choice = ()
        loss = 0.0
        if arm == "grad":
            prior = snapshot(net, opt)
            loss = train(a, a + g.PULSE, full)
            scores = coherence(net, opt, prior, g.PULSE)
            del prior
            choice = g.select(scores, k)
        for lo, hi, route in g.segments(size, arm, a, choice):
            if arm == "grad" and lo == a:
                continue
            loss += train(lo, hi, route)
        work += sync() - tick
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite loss")
        metrics = evaluate(net, signal, d)
        elapsed = sync() - begin
        digest = None
        if end in (n // 2, n):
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


def run(size, seed):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    w, depth, p.BATCH, p.STEPS, _, p.PEAK, *_ = g.SIZES[size]
    p.SEED = seed
    data = inputs(Path("corpus"), True)
    arr = data["train"].reshape(-1, p.BATCH, 129)
    arr = arr[np.random.default_rng(seed).permutation(len(arr))[: p.STEPS]]
    validation = data["signal"]
    evaluate = score
    meta = [p.STEPS * p.BATCH * 128, len(validation) * 128]
    torch.manual_seed(seed)
    if size != "pilot":
        from code_lexicon import dictionary, digest, encode
        from selective_tokens import score as evaluate

        vocab = dictionary(data["train"][:32768])

        def pack(rows):
            return np.asarray(
                [encode(row, vocab) for row in rows.reshape(-1, 129)], dtype=np.int16
            ).reshape(rows.shape)

        arr, validation = pack(arr), pack(validation)
        meta = [
            int((arr[..., 1:] != -100).sum()),
            int((validation[:, 1:] != -100).sum()),
            digest(vocab),
        ]
    net = initialize(size)
    sha = hash_state(net.state_dict())
    emit(
        "config",
        size,
        seed,
        hashlib.sha256(arr).hexdigest(),
        hashlib.sha256(validation).hexdigest(),
        meta,
        sha,
        torch.cuda.get_device_name(),
        str(torch.__version__),
        np.__version__,
    )
    batches = torch.tensor(arr, device="cuda", dtype=torch.long)
    signal = torch.tensor(validation, device="cuda", dtype=torch.long)
    base = net.cuda()
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        tmp = copy.deepcopy(base)
        warm = ActiveGraph(tmp, optimizer(tmp))
        for i in range(10):
            warm(batches[i], i + 1, tuple(range(depth)))
        evaluate(tmp, signal, depth)
        sync()
        del warm, tmp
        for arm in g.order(size, seed):
            fit(size, arm, base, sha, batches, signal, evaluate)
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
