"""Depth expansion from a common full-size state with exact identity blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from stream_plan import DEPTH, INITIAL, WIDTH


class Block(nn.Module):
    def __init__(self, width, identity):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)
        for layer in (self.qkv, self.out, self.up, self.down):
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
            if layer in (self.out, self.down):
                if identity:
                    nn.init.zeros_(layer.weight)
                else:
                    nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * INITIAL))
            else:
                nn.init.normal_(layer.weight, std=0.02)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class StreamLM(nn.Module):
    def __init__(self, width=WIDTH, depth=DEPTH, initial=INITIAL):
        super().__init__()
        if not (width % 4 == 0 and 0 < initial < depth):
            raise ValueError("Invalid architecture")
        self.embed = nn.Embedding(256, width)
        self.pos = nn.Parameter(torch.empty(128, width))
        self.blocks = nn.ModuleList(Block(width, i >= initial) for i in range(depth))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256, bias=False)
        for p in (self.embed.weight, self.pos, self.head.weight):
            nn.init.normal_(p, std=0.02)

    def forward(self, x, depth=None):
        h = self.embed(x) + self.pos[: x.shape[1]]
        for i, block in enumerate(self.blocks):
            if i == depth:
                break
            h = block(h)
        return self.head(self.norm(h))
