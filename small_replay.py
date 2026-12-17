"""One fixed-shape CUDA graph. The reference uses the same device learning rate."""

import torch

import small_plan as p
from small_train import batch_step


class FullSteps:
    def __init__(self, net, opt, replay):
        self.net = net
        self.opt = opt
        self.replay = replay
        self.rate = torch.zeros((), device="cuda")
        self.opt.param_groups[0].update(lr=self.rate, capturable=True)
        self.graph = None

    def __call__(self, batch, step):
        self.rate.fill_(p.rate(step))
        if not self.replay or step <= 8:
            return batch_step(self.net, self.opt, batch, p.DEPTH)
        if self.graph is None:
            self.opt.zero_grad(set_to_none=True)
            self.static = batch.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.loss = batch_step(self.net, self.opt, self.static, p.DEPTH)
        else:
            self.static.copy_(batch)
        self.graph.replay()
        return self.loss
