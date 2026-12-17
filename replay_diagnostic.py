"""Repeat the 303M trajectory within each backend before attributing divergence."""

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path


def compare(rows):
    if [r["arm"] for r in rows] != ["eager", "graph", "graph", "eager"]:
        raise ValueError("Incomplete ABBA diagnostic")
    if len({r["initial"] for r in rows}) != 1:
        raise ValueError("Mismatched initial weights")
    output = []
    for i, j in ((0, 3), (1, 2), (0, 1), (3, 2)):
        a, b = rows[i], rows[j]
        if (
            len(a["loss"]) != 48
            or len(b["loss"]) != 48
            or not all(math.isfinite(x) for x in a["loss"] + b["loss"])
        ):
            raise ValueError("Incomplete or nonfinite losses")
        first = next(
            (
                k
                for k, (x, y) in enumerate(zip(a["loss"], b["loss"], strict=True), 1)
                if x != y
            ),
            None,
        )
        output.append(
            dict(
                pair=[i, j],
                first_loss_difference=first,
                before_capture_equal=a["step8"] == b["step8"],
                final_equal=a["step48"] == b["step48"],
            )
        )
    return output


def run(root, strict, download):
    if strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from contextlib import nullcontext

    import numpy as np
    import torch

    import small_plan as p
    from replay_scale import SEED, N
    from replay_scale_report import STREAM
    from replay_steps import ActiveGraph
    from small_data import inputs
    from stream_bench import fingerprint
    from stream_model import StreamLM

    if strict:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        torch.use_deterministic_algorithms(True)
        context = sdpa_kernel(SDPBackend.MATH)
    else:
        context = nullcontext()
    torch.set_num_threads(4)
    p.BATCH, p.PEAK = 8, 0.0003
    data = inputs(root, download)["train"].reshape(-1, 8, 129)
    arr = data[np.random.default_rng(SEED).permutation(len(data))[:N]]
    if hashlib.sha256(arr).hexdigest() != STREAM:
        raise ValueError("Input mismatch")
    batches = torch.tensor(arr[:48], device="cuda", dtype=torch.long)
    torch.manual_seed(SEED)
    base = StreamLM(1024, 24, 4)
    torch.cuda.synchronize()
    records = []
    print(
        json.dumps(
            dict(
                strict=strict,
                torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),
                stream=STREAM,
            )
        ),
        flush=True,
    )
    with context, torch.cuda.stream(torch.cuda.Stream()):
        for backend in ("eager", "graph", "graph", "eager"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(SEED)
            net = copy.deepcopy(base).cuda()
            opt = torch.optim.AdamW(
                net.parameters(),
                lr=p.PEAK,
                betas=(0.9, 0.95),
                weight_decay=0.01,
                fused=True,
            )
            steps = ActiveGraph(net, opt, backend == "graph")
            r = dict(arm=backend, initial=fingerprint(net), loss=[])
            for i, batch in enumerate(batches, 1):
                r["loss"].append(steps(batch, i, 24).item())
                if i in (8, 48):
                    r[f"step{i}"] = fingerprint(net)
            if steps.captures != int(backend == "graph") or any(
                int(opt.state[v]["step"].item()) != 48 for v in net.parameters()
            ):
                raise ValueError("Execution mismatch")
            records.append(r)
            print(json.dumps(r, allow_nan=False), flush=True)
            del steps, opt, net
    print(json.dumps(compare(records)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    run(args.data, args.strict, args.download)
