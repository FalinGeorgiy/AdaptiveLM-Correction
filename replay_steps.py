"""One active graph per optimizer state and depth. No replay across a restore."""

import torch

import small_plan as p
from small_train import batch_step


class ActiveGraph:
    def __init__(self, net, opt, enabled=True):
        self.net = net
        self.opt = opt
        self.enabled = enabled
        self.depth = None
        self.captures = 0
        self.rates = []
        for g in opt.param_groups:
            t = torch.zeros((), device="cuda")
            g.update(lr=t, capturable=True)
            self.rates.append((t, g.get("start", 0)))

    def __call__(self, batch, step, depth):
        if depth != self.depth:
            self.graph = None
            self.depth = depth
            self.age = 0
        self.age += 1
        for lr, start in self.rates:
            lr.fill_(p.local_rate(step, start))
        if not self.enabled or self.age <= 8:
            return batch_step(self.net, self.opt, batch, depth)
        if self.graph is None:
            self.opt.zero_grad(set_to_none=True)
            self.static = batch.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.loss = batch_step(self.net, self.opt, self.static, depth)
            self.captures += 1
        else:
            self.static.copy_(batch)
        self.graph.replay()
        return self.loss
