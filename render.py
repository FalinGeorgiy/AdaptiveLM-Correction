"""Generate one portable HTML report from the two result folders, without MLX."""

import argparse
import json
from pathlib import Path
from statistics import median

from analyze import analyze, read


def report(main, followup, output):
    a = analyze(main)
    b = analyze(followup)
    metadata = read(main / "manifest.json")
    delayed = read(followup / "manifest.json")
    if any(
        metadata[k] != delayed[k]
        for k in ("datasets", "hardware", "device", "mlx", "config", "mix", "shrink")
    ):
        raise ValueError("Check differences between series")
    b["gaps"] = {}
    for split in b["splits"]:
        runs = [p for p in b["pairs"] if p["split"] == split]
        b["gaps"][split] = {}
        for mode in ("full", "early", "late"):
            curves = []
            for p in runs:
                log = read(followup / "runs" / f"{p['seed']}-{mode}.json")
                curves.append([e["valid"]["bpb"] - p["goal"] for e in log["epochs"]])
            b["gaps"][split][mode] = [
                median(values) for values in zip(*curves, strict=True)
            ]
    a["device"] = metadata["hardware"]
    a["delay"] = b
    template = Path(__file__).with_name("report.template.html").read_text()
    assert template.count("__DATA__") == 1
    data = json.dumps(a, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(template.replace("__DATA__", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main", type=Path)
    p.add_argument("followup", type=Path)
    p.add_argument("output", type=Path)
    report(**vars(p.parse_args()))
