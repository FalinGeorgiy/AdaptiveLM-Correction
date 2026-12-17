"""Look ahead from a common training state. No validation or test labels in updates."""

import copy
import math
import random

import numpy as np
import torch

import small_plan as p
from small_train import model, optimizer, score, sync, update

NEXT = {4: 6, 6: 8, 8: 12}
SHORT, LONG = 64, 512


def work(depth):
    # Estimated dense training FLOPs per update, matching small_frontier.
    w = p.WIDTH
    return 3 * p.BATCH * 128 * (depth * (24 * w * w + 4 * 128 * w) + 512 * w)


def limits(depth, horizon):
    other = NEXT[depth]
    return {depth: horizon, other: horizon * work(depth) // work(other)}


def prefer(base, stay, grow):
    """Compare gain per actual estimated FLOP with a guard against lost accuracy."""
    for r in (base, stay, grow):
        if not (0 <= r["bpb"] < math.inf and 0 <= r["accuracy"] <= 1):
            raise ValueError("Invalid probe")
    return (
        stay["bpb"] - grow["bpb"] >= p.MARGIN
        and grow["bpb"] < base["bpb"]
        and grow["accuracy"] >= stay["accuracy"]
        and (base["bpb"] - grow["bpb"]) / grow["flops"]
        > (base["bpb"] - stay["bpb"]) / stay["flops"]
    )


class Branches:
    """The stream is immutable. Cursor counts completed updates, not discarded probes."""

    def __init__(self, batches, signal):
        self.batches, self.signal = batches, signal
        self.net = model().cuda()
        self.opt = optimizer(self.net)
        self.cursor, self.depth = 0, p.SHORT

    def snapshot(self):
        return (
            copy.deepcopy(self.net.state_dict()),
            copy.deepcopy(self.opt.state_dict()),
            self.cursor,
            self.depth,
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all(),
        )

    def restore(self, state):
        weights, opt, self.cursor, self.depth, py, numpy, cpu, cuda = state
        self.net.load_state_dict(weights)
        # Optimizer state may otherwise share device storage with the snapshot.
        self.opt.load_state_dict(copy.deepcopy(opt))
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state_all(cuda)

    def advance(self, depth, count):
        if (
            count <= 0
            or self.cursor + count > len(self.batches)
            or depth not in (self.depth, NEXT.get(self.depth))
        ):
            raise ValueError("Invalid branch")
        if depth != self.depth:
            x = self.batches[self.cursor, :2, :-1]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if not torch.equal(self.net(x, self.depth), self.net(x, depth)):
                    raise ValueError("Non-neutral transfer")
        self.depth = depth
        loss = 0.0
        for _ in range(count):
            loss += update(
                self.net, self.opt, self.batches[self.cursor], depth, self.cursor + 1
            )
            self.cursor += 1
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite update")

    def metric(self):
        return score(self.net, self.signal, self.depth)

    def fork(self, *, offline, reverse=False):
        """Offline returns to the origin. Online retains only the winning short branch."""
        start = sync()
        here = self.depth
        other = NEXT[here]
        horizons = (SHORT, LONG) if offline else (SHORT,)
        if self.cursor + horizons[-1] > len(self.batches):
            raise ValueError("Insufficient remaining rows for both branches")
        origin = self.snapshot()
        before = self.metric()
        reports = {k: {} for k in horizons}
        saved = {}
        probes = 0
        try:
            for d in (other, here) if reverse else (here, other):
                self.restore(origin)
                offset = 0
                t = sync()
                for k in horizons:
                    steps = limits(here, k)[d]
                    self.advance(d, steps - offset)
                    probes += steps - offset
                    offset = steps
                    m = self.metric()
                    reports[k][d] = dict(
                        **m, updates=steps, flops=steps * work(d), seconds=sync() - t
                    )
                if not offline:
                    saved[d] = self.snapshot()
            choices = {
                k: prefer(before, results[here], results[other])
                for k, results in reports.items()
            }
            self.restore(
                origin if offline else saved[other if choices[SHORT] else here]
            )
        except BaseException:
            self.restore(origin)
            raise
        return dict(
            step=origin[2],
            depth=here,
            base=before,
            probes=reports,
            choices=choices,
            reverse=reverse,
            online=not offline,
            executed=probes,
            retained=self.cursor - origin[2],
            total=sync() - start,
        )
