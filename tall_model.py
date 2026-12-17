"""Twenty-four pre-norm blocks with five heads, for the long code run."""

import torch
from torch import nn
from torch.nn import functional as F

from gradient_train import Routed
from stream_model import Block

DEPTH = 24
WIDTH = 320
BATCH = 64
N = 12288
FIXED = (1, 2, 3, 4, 6, 8, 12, 24)


class TallBlock(Block):
    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, t, 3, 5, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, w))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Tall(Routed):
    def __init__(self):
        nn.Module.__init__(self)
        w = WIDTH
        self.embed = nn.Embedding(4096, w)
        self.pos = nn.Parameter(torch.empty(128, w))
        self.blocks = nn.ModuleList(TallBlock(w, i >= 4) for i in range(DEPTH))
        self.norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, 4096, bias=False)
        for t in (self.embed.weight, self.pos, self.head.weight):
            nn.init.normal_(t, std=0.02)
        with torch.no_grad():
            for block in self.blocks[:4]:
                block.down.weight.mul_(0.5)
                block.out.weight.mul_(0.5)
