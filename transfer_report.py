"""Recompute the validation choice and next-token metrics from aggregate counts."""

import argparse
import hashlib
import math
from pathlib import Path

from analyze import read
from pretrained import MIX, MODEL, REVISION


def markdown(folder):
    record = read(folder / "transfer.json")
    meta = record["metadata"]
    if (meta["model"], meta["revision"]) != (MODEL, REVISION) or meta[
        "script_sha256"
    ] != hashlib.sha256(
        Path(__file__).with_name("pretrained.py").read_bytes()
    ).hexdigest():
        raise ValueError("Unexpected checkpoint or evaluation code")
    splits = record["splits"]
    datasets = read(folder / "t4" / "manifest.json")["datasets"]
    for part in ("a", "b"):
        s = splits[part]
        if s["datasets"] != datasets[part]:
            raise ValueError("Changed source rows")
        for stage in ("valid", "test"):
            rows = s[stage]
            expected = MIX if stage == "valid" else sorted({0, 0.1, record["selected"]})
            if [x["mix"] for x in rows] != list(expected):
                raise ValueError("Unexpected settings")
            if len({(x["tokens"], x["matched"]) for x in rows}) != 1:
                raise ValueError("Unpaired predictions")
            for x in rows:
                if not (
                    0 <= x["matched"] <= x["tokens"]
                    and 0 <= x["correct"] <= x["tokens"]
                    and 0 < x["bits_per_token"] < math.inf
                    and x["accuracy"] == x["correct"] / x["tokens"]
                ):
                    raise ValueError("Invalid next-token metrics")

    def score(i):
        return sum(
            s["valid"][i]["bits_per_token"] * s["valid"][i]["tokens"]
            for s in splits.values()
        )

    chosen = MIX[min(range(len(MIX)), key=score)]
    if chosen != record["selected"]:
        raise ValueError("Choice conflicts with validation scores")
    lines = [
        "# Frozen code model transfer",
        "",
        f"[{MODEL}](https://huggingface.co/{MODEL}/tree/{REVISION}) has {meta['parameters']:,} parameters. We used {meta['dtype']} on a {meta['hardware']}. The model and tokenizer are fixed. A separate table counts training continuations of two or three tokens. It must remain available at inference.",
        "",
        f"The [predefined rule](../pretrained_protocol.md) selected a maximum mixing weight of {chosen:.2f} on pooled validation loss. The actual weight decreases with fewer observations. The zero row is the unmodified model. See [raw metrics and versions](transfer.json).",
        "",
        "| Split | Maximum weight | Context matches | Test bits per token | Correct | Test accuracy | Extra correct |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    passing = True
    for part, s in splits.items():
        base = s["test"][0]
        for x in s["test"]:
            if x["mix"] == chosen:
                passing &= (
                    x["bits_per_token"] < base["bits_per_token"]
                    and x["accuracy"] >= base["accuracy"]
                )
            lines.append(
                f"| {part.upper()} | {x['mix']:.2f} | {x['matched']}/{x['tokens']} | {x['bits_per_token']:.4f} | {x['correct']} | {x['accuracy']:.2%} | {x['correct'] - base['correct']:+d} |"
            )
    verdict = (
        "Both splits meet the transfer criterion."
        if passing
        else "The two-split transfer criterion was missed."
    )
    lines += [
        "",
        f"{verdict} The comparison measures next-token prediction. It makes no claim about training speed or functional code correctness.",
        "",
        "## Validation and exclusions",
        "",
        "| Maximum weight | A bits per token | B bits per token | Pooled bits per token |",
        "|---:|---:|---:|---:|",
    ]
    total = sum(s["valid"][0]["tokens"] for s in splits.values())
    for i, m in enumerate(MIX):
        lines.append(
            f"| {m:.2f} | {splits['a']['valid'][i]['bits_per_token']:.4f} | {splits['b']['valid'][i]['bits_per_token']:.4f} | {score(i) / total:.4f} |"
        )
    lines += [
        "",
        "The tokenizer reads each window independently. The first token has no target score. Rows that split a UTF-8 character are skipped. The pretrained corpus may overlap the evaluation projects.",
        "",
    ]
    for part, s in splits.items():
        drop = s["skipped"]
        lines.append(
            f"- Split {part.upper()} excluded {drop['train']} training, {drop['valid']} validation and {drop['test']} test windows."
        )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(markdown(p.parse_args().folder))
