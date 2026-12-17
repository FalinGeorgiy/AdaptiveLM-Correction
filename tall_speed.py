"""Short synthetic throughput screen for choosing hardware. No quality metrics."""

import json
from statistics import median

import torch

import small_plan as p
from replay_steps import ActiveGraph
from small_train import optimizer, sync
from tall_model import BATCH, DEPTH, FIXED, N, Tall


def run():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    p.STEPS = N
    p.PEAK = 0.0006
    torch.manual_seed(261733)
    net = Tall().cuda()
    data = torch.randint(0, 4096, (32, BATCH, 129), device="cuda")
    times = {}
    sync()
    with torch.cuda.stream(torch.cuda.Stream()):
        runner = ActiveGraph(net, optimizer(net))
        step = 0
        for d in (DEPTH, 2, 6):

            def chunk(n):
                nonlocal step
                begin = sync()
                for _ in range(n):
                    step += 1
                    runner(data[step % 32], step, tuple(range(d)))
                return (sync() - begin) / n

            chunk(16)
            times[d] = [chunk(32) for _ in range(3)]

    def estimate(d):
        lo, hi = (2, 6) if d <= 6 else (6, 24)
        return median(times[lo]) + (d - lo) / (hi - lo) * (
            median(times[hi]) - median(times[lo])
        )

    sparse = (N // 256) * 16 + 128
    duration = sum(N * estimate(d) for d in FIXED) + 2 * (
        sparse * estimate(DEPTH) + (N - sparse) * estimate(2)
    )
    print(
        "SPEED",
        json.dumps(
            [
                torch.cuda.get_device_name(),
                sum(v.numel() for v in net.parameters()),
                times,
                duration,
                torch.cuda.max_memory_allocated(),
            ]
        ),
        flush=True,
    )
    print("SMALL_OK", flush=True)


if __name__ == "__main__":
    run()
