"""Restartable quality diagnostics. Elapsed times never enter the registered trial."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

import auto_plan as p
from auto_data import inputs
from auto_train import device_rows, make_optimizer, restore, step, verify_counts
from depth_fork import state_hash
from stream_bench import fingerprint, neutral, save, score
from stream_data import sha
from stream_model import StreamLM


def atomic_weights(path, record):
    # The previous complete file remains available until the new write closes.
    pending = path.with_suffix(".partial")
    torch.save(record, pending)
    pending.replace(path)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def snapshot(path, run_id, model, opt, amp, log):
    atomic_weights(
        path,
        dict(
            run_id=run_id,
            log=log,
            model=model.state_dict(),
            opt=opt.state_dict(),
            scaler=amp.state_dict(),
            weights=fingerprint(model),
            optimizer=state_hash(model, opt, amp),
        ),
    )


def validate_position(log):
    arm = log["arm"]
    curve = log["curve"]
    i = curve[-1]["step"]
    if (
        i < 0
        or i > p.STEPS
        or [row["step"] for row in curve] != list(range(0, i + 1, p.CHECK))
    ):
        raise ValueError("Invalid grid in recovery state")
    expected = 0 if arm == "full" else None
    if arm == "auto":
        expected = p.switch_at(curve[:-1] if i == p.STEPS else curve)
    if log["switch"] != expected:
        raise ValueError("Invalid switch in recovery state")
    return i


def recover(path, run_id, model, opt, amp):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if raw["run_id"] != run_id:
        raise ValueError("Input, code or configuration changed")
    log = raw["log"]
    i = validate_position(log)
    model.load_state_dict(raw["model"])
    opt.load_state_dict(raw["opt"])
    amp.load_state_dict(raw["scaler"])
    if (
        fingerprint(model) != raw["weights"]
        or state_hash(model, opt, amp) != raw["optimizer"]
    ):
        raise ValueError("Training state mismatch")
    switch = log["switch"]
    for name, param in model.named_parameters():
        late = name.startswith("blocks.") and int(name.split(".")[1]) >= p.SHORT
        expected = i if not late else (0 if switch is None else i - switch)
        actual = int(opt.state[param]["step"].item()) if param in opt.state else 0
        if actual != expected:
            raise ValueError("Wrong optimizer counter")
    return log


def train_arm(out, arm, shape, seed, run_id, arrays, every, pause):
    state = out / "progress.pt"
    torch.manual_seed(seed)
    m = StreamLM(*shape).cuda()
    opt = make_optimizer(m)
    amp = torch.amp.GradScaler("cuda", init_scale=512.0, growth_interval=4096)
    batches = device_rows(arrays["train"]).view(p.STEPS, p.BATCH, 129)
    signal, watch = map(device_rows, (arrays["signal"], arrays["watch"]))
    probe = batches[0, :2, :-1]
    initial = fingerprint(m)
    if state.exists():
        log = recover(state, run_id, m, opt, amp)
        if log["arm"] != arm or log["initial"] != initial:
            raise ValueError("Wrong starting weights or arm")
        last = log["curve"][-1]
        if score(m, watch) != last["watch"] or score(m, signal) != last["signal"]:
            raise ValueError("Validation mismatch on recovery")
        start = last["step"] + 1
        print("Restored", arm, start - 1, flush=True)
    else:
        neutral(m, probe)
        log = dict(
            arm=arm,
            initial=initial,
            switch=0 if arm == "full" else None,
            curve=[],
            overflows=0,
        )
        start = 0
    for i in range(start, p.STEPS + 1):
        if i:
            _, retry = step(m, opt, amp, batches[i - 1], i, log["switch"])
            log["overflows"] += retry
        if i % p.CHECK:
            continue
        row = dict(step=i, signal=score(m, signal), watch=score(m, watch))
        log["curve"].append(row)
        if arm == "auto" and log["switch"] is None and i < p.STEPS:
            decision = p.switch_at(log["curve"])
            if decision is not None:
                neutral(m, probe)
                log["switch"] = decision
        print(arm, i, log["switch"], row["watch"]["bpb"], flush=True)
        if i and i < p.STEPS and i % every == 0:
            snapshot(state, run_id, m, opt, amp, log)
            print("Saved", arm, i, flush=True)
            if pause:
                return False
    switch = log["switch"]
    verify_counts(m, opt, p.STEPS if switch is None else switch)
    if switch is None:
        neutral(m, probe)
    log["final"] = fingerprint(m)
    atomic_weights(out / "weights.pt", m.state_dict())
    del m, opt, amp
    m = restore(out / "weights.pt", shape, log["final"])
    if score(m, watch) != log["curve"][-1]["watch"]:
        raise ValueError("Final checkpoint mismatch")
    save(out / "completed.json", dict(run_id=run_id, **log))
    state.unlink(missing_ok=True)
    return True


def run(root, download, out, size, seed, every, pause):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if every <= 0 or every % p.CHECK or every >= p.STEPS:
        raise ValueError("Use a positive multiple of 256 below the training budget")
    arrays, info = inputs(root, download, seed)
    shape = p.SHAPES[size]
    order = p.ORDER if size == "114M" else p.ORDER[::-1]
    names = (
        "auto_train.py",
        "auto_plan.py",
        "auto_data.py",
        "stream_model.py",
        "stream_bench.py",
        "stream_data.py",
        "stream_plan.py",
        "depth_fork.py",
        "recovery_train.py",
    )
    cfg = dict(
        mode="recovery-only",
        size=size,
        seed=seed,
        shape=list(shape),
        order=list(order),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name(),
        every=every,
        sources={k: sha((Path(__file__).parent / k).read_bytes()) for k in names},
        **info,
    )
    header = out / "recovery.json"
    if header.exists():
        if json.loads(header.read_bytes()) != cfg:
            raise ValueError("Cannot combine different recovery configurations")
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(header, cfg)
    complete = {}
    for arm in order:
        folder = out / arm
        folder.mkdir(exist_ok=True)
        marker = folder / "completed.json"
        identity = key([cfg, arm])
        if not marker.exists():
            gc.collect()
            torch.cuda.empty_cache()
            if not train_arm(folder, arm, shape, seed, identity, arrays, every, pause):
                return
            if pause:
                print("Arm complete. Run again to continue.", flush=True)
                return
        record = json.loads(marker.read_bytes())
        if (
            record["run_id"] != identity
            or record["arm"] != arm
            or validate_position(record) != p.STEPS
        ):
            raise ValueError("Different or incomplete arm")
        complete[arm] = record
    if len({r["initial"] for r in complete.values()}) != 1:
        raise ValueError("Different starts")
    result = out / "quality.json"
    if not result.exists():
        test = device_rows(arrays["test"])
        scores = {}
        for arm, r in complete.items():
            m = restore(out / arm / "weights.pt", shape, r["final"])
            scores[arm] = dict(
                switch=r["switch"], test=score(m, test), watch=r["curve"][-1]["watch"]
            )
            del m
        save(result, dict(mode=cfg["mode"], config=key(cfg), results=scores))
    print(result.read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--size", choices=p.SHAPES, default="303M")
    ap.add_argument("--seed", type=int, default=p.SEED)
    ap.add_argument("--every", type=int, default=2048)
    ap.add_argument("--pause", action="store_true")
    args = ap.parse_args()
    run(
        args.data, args.download, args.out, args.size, args.seed, args.every, args.pause
    )
