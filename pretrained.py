"""Test a token count overlay on a frozen code model. No gradients or distillation."""

import argparse
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-1.5B"
REVISION = "df3ce67c0e24480f20468b6ef2894622d69eb73b"
MIX = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80)


def fit(rows):
    counts = defaultdict(Counter)
    for row in rows:
        for i in range(2, len(row)):
            for n in range(2, min(i, 3) + 1):
                counts[tuple(row[i - n : i])][row[i]] += 1
    return {key: c for key, c in counts.items() if c.total() >= 2}


def lookup(counts, row, position):
    for n in range(min(position, 3), 1, -1):
        key = tuple(row[position - n : position])
        if key in counts:
            return counts[key]
    return {}


def interpolate(gold, top, probs, counts, mix):
    """Only tokens receiving a bonus can overtake the original top token."""
    total = sum(counts.values())
    alpha = mix / (8 + total)
    keep = 1 - alpha * total

    def prob(tok):
        return keep * probs[tok] + alpha * counts.get(tok, 0)

    winner = max((top, *counts), key=lambda tok: (prob(tok), -tok))
    return -math.log2(prob(gold)), int(winner == gold)


def tokenize(tokenizer, windows):
    rows = []
    skipped = 0
    for w in windows:
        try:
            text = w.tobytes().decode("utf-8")
        except UnicodeDecodeError:
            skipped += 1
            continue
        row = tokenizer.encode(text, add_special_tokens=False)
        if len(row) < 2:
            raise ValueError("Need a next-token target")
        rows.append(row)
    return rows, skipped


def score(torch, model, rows, counts, weights, pad):
    losses = [0.0] * len(weights)
    hits = [0] * len(weights)
    tokens = matches = 0
    for j in range(0, len(rows), 8):
        batch = rows[j : j + 8]
        width = max(map(len, batch)) - 1
        x = torch.tensor(
            [r[:-1] + [pad] * (width - len(r) + 1) for r in batch], device="cuda"
        )
        # Right padding never enters the prefix of a scored position.
        z = model(input_ids=x, use_cache=False).logits
        locations, targets, bonuses = [], [], []
        for b, row in enumerate(batch):
            for i in range(1, len(row)):
                locations.append(b * width + i - 1)
                targets.append(row[i])
                bonuses.append(lookup(counts, row, i))
        z = z.flatten(0, 1)[locations].float()
        logp = z.log_softmax(-1)
        tops = z.argmax(-1).tolist()
        pairs = list(zip(targets, tops, bonuses, strict=True))
        keys = [list(dict.fromkeys((gold, top, *c))) for gold, top, c in pairs]
        selected = [(i, k) for i, ids in enumerate(keys) for k in ids]
        a, b = zip(*selected, strict=True)
        values = iter(logp[list(a), list(b)].tolist())
        for (gold, top, c), ids in zip(pairs, keys, strict=True):
            probs = {k: math.exp(next(values)) for k in ids}
            matches += bool(c)
            tokens += 1
            for i, mix in enumerate(weights):
                loss, hit = interpolate(gold, top, probs, c, mix)
                losses[i] += loss
                hits[i] += hit
        del z, logp
    return [
        dict(
            mix=m,
            tokens=tokens,
            matched=matches,
            bits_per_token=losses[i] / tokens,
            accuracy=hits[i] / tokens,
            correct=hits[i],
        )
        for i, m in enumerate(weights)
    ]


def run(data, out):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from corpus import prepare
    from samples import datasets, transfer_data

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the frozen reference")
    prepare(data)
    opts = dict(revision=REVISION, trust_remote_code=False, token=False)
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, **opts, use_safetensors=True, dtype=torch.float16
        )
        .eval()
        .requires_grad_(False)
        .to("cuda")
    )
    meta = dict(
        model=MODEL,
        revision=REVISION,
        hardware=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in model.parameters()),
        dtype=str(next(model.parameters()).dtype),
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    results = {}
    pending = {}
    with torch.inference_mode():
        for key, d in [("a", datasets(data)), ("b", transfer_data(data))]:
            rows, skipped = {}, {}
            for part, windows in d.items():
                rows[part], skipped[part] = tokenize(tok, windows)
            counts = fit(rows["train"])
            pending[key] = rows["test"], counts
            valid = score(torch, model, rows["valid"], counts, MIX, tok.eos_token_id)
            results[key] = dict(
                valid=valid,
                skipped=skipped,
                contexts=len(counts),
                datasets={
                    part: hashlib.sha256(w.tobytes()).hexdigest()
                    for part, w in d.items()
                },
            )

        # Select one coefficient on the two validation sets before scoring either test.
        def cost(i):
            return sum(
                r["valid"][i]["bits_per_token"] * r["valid"][i]["tokens"]
                for r in results.values()
            )

        mix = MIX[min(range(len(MIX)), key=cost)]
        print("Selected mixture", mix, flush=True)
        for key, (rows, counts) in pending.items():
            weights = sorted({0.0, 0.10, mix})
            results[key]["test"] = score(
                torch, model, rows, counts, weights, tok.eos_token_id
            )
            print(key, results[key]["test"], flush=True)
    out.write_text(
        json.dumps(
            dict(metadata=meta, selected=mix, splits=results), indent=2, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
