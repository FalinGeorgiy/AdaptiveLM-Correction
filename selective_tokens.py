"""A wider autoregressive code transformer with a 4096-entry vocabulary."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import small_plan as p
from code_lexicon import IGNORE, dictionary, digest, encode
from stream_model import Block, StreamLM


class TokenBlock(Block):
    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, 11, w // 11)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, w))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class TokenLM(StreamLM):
    def __init__(self, width=1408, depth=12):
        nn.Module.__init__(self)
        self.embed = nn.Embedding(4096, width)
        self.pos = nn.Parameter(torch.empty(128, width))
        self.blocks = nn.ModuleList(TokenBlock(width, i >= 4) for i in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 4096, bias=False)
        for t in (self.embed.weight, self.pos, self.head.weight):
            nn.init.normal_(t, std=0.02)
        with torch.no_grad():
            for block in self.blocks[:4]:
                block.down.weight.mul_(0.5)
                block.out.weight.mul_(0.5)

    def forward(self, x, depth=None):
        # Causal attention makes right-padding invisible to all scored targets.
        return super().forward(x.clamp_min(0), depth)


@torch.no_grad()
def score(net, signal, depth):
    loss = correct = count = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for rows in signal.split(p.BATCH):
            x, y = rows[:, :-1], rows[:, 1:]
            z = net(x, depth)
            loss += F.cross_entropy(
                z.flatten(0, 1), y.reshape(-1), ignore_index=IGNORE, reduction="sum"
            )
            correct += ((z.argmax(-1) == y) & (y != IGNORE)).sum()
            count += (y != IGNORE).sum()
    return dict(
        bpb=loss.item() / (len(signal) * 128 * math.log(2)),
        accuracy=correct.item() / count.item(),
    )


def prepare(arr, validation, train):
    words = dictionary(train[:32768])

    def pack(a):
        return np.asarray(
            [encode(row, words) for row in a.reshape(-1, 129)], dtype=np.int16
        ).reshape(a.shape)

    batches = pack(arr)
    signal = pack(validation)
    torch.manual_seed(p.SEED)
    net = TokenLM()
    extra = [
        int((batches[..., 1:] != IGNORE).sum()),
        int((signal[:, 1:] != IGNORE).sum()),
        digest(words),
    ]
    return net, batches, signal, score, extra
