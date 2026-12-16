"""Validate the timing and quality records without importing MLX or NumPy."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze import first_event, read
from context_design import METHODS, ORDERS, split
from count_report import score_check

EPOCHS = dict(full=12, count=4, direct=0, context=1, wide=1)
WIDE_ORDERS = {"731": ["full", "wide"], "741": ["wide", "full"]}


def validate(log, seed, part, method, parameters):
    epochs = EPOCHS[method]
    if (
        log["method"] != method
        or log["seed"] != seed
        or log["split"] != part
        or log["parameters"] != parameters
        or log["steps"] != epochs * 8
        or len(log["epochs"]) != max(epochs, 1)
        or not 0 <= log["reload_gap"] <= 1e-5
        or not 0 <= log["build_s"] < log["elapsed_s"] < math.inf
        or (log["build_s"] > 0) != (method != "full")
    ):
        raise ValueError(f"Bad metadata for {seed}-{method}")
    score_check(log["test"], 16384)
    t = log["build_s"]
    for i, event in enumerate(log["epochs"], int(epochs > 0)):
        if event["epoch"] != i or not t < event["elapsed_s"] <= log["elapsed_s"]:
            raise ValueError("Invalid validation record")
        score_check(event["valid"], 12288)
        t = event["elapsed_s"]


def compare(candidate, baseline):
    best = min(e["valid"]["bpb"] for e in baseline["epochs"])
    if baseline["method"] == "full":
        reference = first_event(baseline, best + 0.03)["elapsed_s"]
    else:
        reference = baseline["elapsed_s"]
    checks = dict(
        faster=candidate["elapsed_s"] < reference,
        validation=candidate["epochs"][-1]["valid"]["bpb"] <= best,
        bpb=candidate["test"]["bpb"] <= baseline["test"]["bpb"],
        accuracy=candidate["test"]["accuracy"] >= baseline["test"]["accuracy"],
    )
    return dict(
        ratio=reference / candidate["elapsed_s"],
        checks=checks,
        passed=all(checks.values()),
    )


def analyze(folder, wide=False):
    meta = read(folder / "manifest.json")
    controls = read(folder / "controls.json")
    plan = WIDE_ORDERS if wide else ORDERS
    arms = ("full", "wide") if wide else METHODS
    if meta["orders"] != plan or set(meta["configs"]) != set(arms):
        raise ValueError("Unexpected methods or ordering")
    width, layers = (768, 16) if wide else (128, 6)
    for name, c in meta["configs"].items():
        if (c["width"], c["layers"], c["epochs"], c["context"], c["batch"]) != (
            width,
            layers,
            EPOCHS[name],
            128,
            32,
        ):
            raise ValueError("Unexpected architecture or budget")
    params = width * (256 + 128 + 256 + 2 + layers * (12 * width + 9))
    expected = {f"{s}-{m}.json" for s, methods in plan.items() for m in methods}
    if {p.name for p in (folder / "runs").glob("*.json")} != expected:
        raise ValueError("Missing or unexpected runs")
    data = {}
    for part in ("a", "b"):
        score_check(controls[part]["valid"], 12288)
        score_check(controls[part]["test"], 16384)
        rows = []
        for key in plan:
            seed = int(key)
            which = {"731": "a", "741": "b"}[key] if wide else split(seed)
            if which != part:
                continue
            logs = {m: read(folder / "runs" / f"{seed}-{m}.json") for m in arms}
            full = logs["full"]
            for method, log in logs.items():
                validate(log, seed, part, method, params)
                if log["base_init"] != full["base_init"] or any(
                    e["order"] != full["epochs"][i]["order"]
                    for i, e in enumerate(log["epochs"])
                    if e["epoch"]
                ):
                    raise ValueError("Unpaired initial weights or training order")
            for method in ("wide",) if wide else ("context", "direct"):
                c = logs[method]
                row = dict(
                    seed=seed,
                    method=method,
                    seconds=c["elapsed_s"],
                    build=c["build_s"],
                    test=c["test"],
                    valid=c["epochs"][-1]["valid"]["bpb"],
                    first=full["epochs"][0],
                    full=compare(c, full),
                )
                if not wide:
                    row["count"] = compare(c, logs["count"])
                rows.append(row)
        summary = {}
        for m in arms:
            runs = [
                read(folder / "runs" / f"{seed}-{m}.json")
                for seed in sorted({r["seed"] for r in rows})
            ]
            summary[m] = dict(
                seconds=median(r["elapsed_s"] for r in runs),
                build=median(r["build_s"] for r in runs),
                best=mean(min(e["valid"]["bpb"] for e in r["epochs"]) for r in runs),
                bpb=mean(r["test"]["bpb"] for r in runs),
                accuracy=mean(r["test"]["accuracy"] for r in runs),
            )
            for base in ("full",) if wide else ("full", "count"):
                pairs = [r[base] for r in rows if r["method"] == m]
                if pairs:
                    summary[m][base] = dict(
                        wins=sum(x["passed"] for x in pairs),
                        ratio=median(x["ratio"] for x in pairs),
                    )
        data[part] = dict(summary=summary, rows=rows, table=controls[part]["test"])
    return dict(hardware=meta["hardware"], parameters=params, splits=data)


def markdown(result):
    wide = result["parameters"] != 1268736
    title = "Wide pilot" if wide else "Three-byte initialization"
    lines = [
        f"# {title} on {result['hardware']}",
        "",
        f"Each network has {result['parameters']:,} parameters. See the [environment, orders and input hashes](manifest.json), [timing records](runs/) and [table scores](controls.json).",
        "",
        "## Time and quality",
        "",
        "Times are medians, including validation. Quality columns are means. Lower bits per byte (BPB) and higher next-byte accuracy are better. The table uses the smoothed probabilities directly. We did not time it.",
        "",
        "| Split | Mode | Updates | Total | Weight construction | Best valid BPB | Test BPB | Test accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for part, d in result["splits"].items():
        for m, s in d["summary"].items():
            lines.append(
                f"| {part.upper()} | {m} | {8 * EPOCHS[m]} | {s['seconds']:.3f} s | {s['build']:.3f} s | {s['best']:.4f} | {s['bpb']:.4f} | {s['accuracy']:.2%} |"
            )
        t = d["table"]
        lines.append(
            f"| {part.upper()} | table | 0 | — | — | — | {t['bpb']:.4f} | {t['accuracy']:.2%} |"
        )
    lines += [
        "",
        "## Paired comparisons",
        "",
        "A win requires less time, final validation BPB no higher than the reference's best and no regression in either test metric. Full gets its first validation time within 0.03 BPB of its own best. "
        + ("" if wide else "Count uses its full four epochs. ")
        + "Each ratio divides reference time by candidate time before taking the median.",
        "",
        "| Split | Candidate | Reference | Wins | Median paired ratio |",
        "|---|---|---|---:|---:|",
    ]
    for part, d in result["splits"].items():
        for m, s in d["summary"].items():
            for base in ("count", "full"):
                if base in s:
                    r = s[base]
                    n = sum(row["method"] == m for row in d["rows"])
                    lines.append(
                        f"| {part.upper()} | {m} | {base} | {r['wins']}/{n} | {r['ratio']:.2f}× |"
                    )
    lines += [
        "",
        "## Individual pairs",
        "",
        "The first two measurements show the random baseline after exactly eight updates. Each candidate uses eight updates or zero for direct. A failed check is listed with its reference.",
        "",
        "| Seed | Candidate | Full at 8 steps | Full valid BPB at 8 | Candidate time | Valid BPB | Test BPB | Test accuracy | vs. count | vs. full | Failed checks |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for d in result["splits"].values():
        for r in d["rows"]:
            t, first = r["test"], r["first"]
            count = f"{r['count']['ratio']:.2f}×" if "count" in r else "—"
            failed = [
                f"{base} {key}"
                for base in ("full", "count")
                if base in r
                for key, ok in r[base]["checks"].items()
                if not ok
            ]
            lines.append(
                f"| {r['seed']} | {r['method']} | {first['elapsed_s']:.3f} s | {first['valid']['bpb']:.4f} | {r['seconds']:.3f} s | {r['valid']:.4f} | {t['bpb']:.4f} | {t['accuracy']:.2%} | {count} | {r['full']['ratio']:.2f}× | {', '.join(failed) or 'None'} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--wide", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    result = analyze(args.folder, args.wide)
    print(
        json.dumps(result, indent=2, allow_nan=False) if args.json else markdown(result)
    )
