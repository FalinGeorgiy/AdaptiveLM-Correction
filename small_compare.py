"""Audit the local-rate and full-depth execution studies separately."""

import argparse
import json
from pathlib import Path

import small_plan as p
from small_horizon_report import read
from small_report import audit, digest
from stream_report import require


def matched(root, graph):
    names = p.BACKENDS if graph else p.LOCAL
    stem = "graphs" if graph else "local"
    controls, growth = read(root)
    cfg, _, records = audit((root / f"{stem}.log").read_text(), names)
    reference = audit((root / "run.log").read_text())[0]
    require(
        cfg == reference and records[0]["initial"] == controls[12]["initial"],
        "Start or environment mismatch",
    )
    job = json.loads((root / f"{stem}.json").read_bytes())
    require(
        job["state"] == "succeeded"
        and job["exit"] == 0
        and job["gpu"] == "rtx_a6000"
        and digest(job["digest"])
        and 0 <= job["cost"] <= 0.15,
        "Job metadata mismatch",
    )
    return controls, growth, dict(zip(names, records, strict=True)), job


def evidence(a, b):
    def common(key):
        return sum(
            x[key] == y[key] for x, y in zip(a["curve"], b["curve"], strict=True)
        )

    target = None
    if a["hit"] and b["hit"]:
        target = (
            a["hit"]["step"] == b["hit"]["step"]
            and a["hit"]["checkpoint"] == b["hit"]["checkpoint"]
        )
    return dict(
        initial=a["initial"] == b["initial"],
        train=common("train"),
        bpb=common("bpb"),
        accuracy=common("accuracy"),
        target=target,
        final=a["end"]["final"] == b["end"]["final"],
    )


def seconds(run):
    return run["hit"]["ready"] if run["hit"] else None


def ratio(a, b):
    if not seconds(a) or not seconds(b):
        return "—"
    return f"{seconds(a) / seconds(b):.3f}×"


def table(runs, ref):
    lines = [
        "| Schedule | Final BPB | Accuracy | Peak MiB | Pass (s) | Target step | Verified target (s) | Time ratio to reference |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in runs.items():
        end = r["curve"][-1]
        hit = r["hit"]
        result = f"{hit['step']:,} | {hit['ready']:.3f}" if hit else "miss | —"
        value = "reference" if r is ref else ratio(ref, r)
        lines.append(
            f"| {name} | {end['bpb']:.6f} | {100 * end['accuracy']:.3f}% | {r['end']['peak'] / 2**20:.1f} | {r['end']['total']:.3f} | {result} | {value} |"
        )
    return lines


def graph_report(ref, runs):
    a, b = runs["eager"], runs["graph"]
    out = [
        "# CUDA graph replay and eager execution",
        "",
        "All twelve blocks train from the first update. Graph ran first. Both backends use a device learning rate. Ratios divide eager time by the other time.",
        "",
        *table({"Eager": a, "Replay": b}, a),
        "",
    ]
    out.extend(
        [
            "| Compared with | Initial hash | Train segments | BPB checks | Accuracy checks | Target hash and step | Final hash |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    n = p.STEPS // p.CHECK
    for name, other in (("Eager", a), ("Earlier scalar-rate full", ref)):
        e = evidence(b, other)

        def match(v):
            return "n/a" if v is None else "equal" if v else "different"

        out.append(
            f"| {name} | {match(e['initial'])} | {e['train']}/{n} | {e['bpb']}/{n} | {e['accuracy']}/{n} | {match(e['target'])} | {match(e['final'])} |"
        )
    out.extend(
        [
            "",
            f"Pass ratio = {a['end']['total']:.3f} / {b['end']['total']:.3f} = {a['end']['total'] / b['end']['total']:.3f}×. The pass includes capture where applicable and checkpoint verification.",
            "",
            f"At {p.STEPS * p.BATCH * 128:,} training targets the verified pass processed {p.STEPS * p.BATCH * 128 / a['end']['total']:,.0f} and {p.STEPS * p.BATCH * 128 / b['end']['total']:,.0f} training targets/s for eager and replay respectively. Pass time saving = {100 * (1 - b['end']['total'] / a['end']['total']):.2f}%.",
            "",
            (
                "The target comparison is censored. Do not interpret the pass ratio as time to the predeclared BPB and accuracy target."
                if not (a["hit"] and b["hit"])
                else "Both variants reached the predeclared target."
            ),
            "",
            "![Full-depth execution by backend](graphs.svg)",
            "",
            "The earlier scalar-rate control is an external consistency check. Only the two device-rate arms ran in the same allocation. This compares execution overhead and cannot establish a benefit from growth. No independent replication or cross-device inference.",
            "",
            "[Protocol](../../small_graph.md) · [Raw log](graphs.log) · [Job](graphs.json)",
        ]
    )
    return out


def local_report(ref, prior, runs):
    staged = prior["staged"]
    renewal = runs["renew"]
    out = [
        "# Learning rates by block age",
        "",
        "The full and original staged controls come from previous allocations. Ratios divide the full reference time by the time to the same verified target. No ratio is reported for a miss.",
        "",
        *table(
            {
                "Full": ref,
                "Original staged": staged,
                "Renewed staged": renewal,
                "Early": runs["early"],
            },
            ref,
        ),
        "",
    ]
    for name, a, b in [
        ("Renewed vs original staged", renewal, staged),
        ("Renewed vs full", renewal, ref),
        ("Early vs full", runs["early"], ref),
    ]:
        x, y = a["curve"][-1], b["curve"][-1]
        db = x["bpb"] - y["bpb"]
        da = (x["accuracy"] - y["accuracy"]) * 100
        label = "met" if db <= 0 and da >= 0 else "missed"
        out.append(
            f"- {name} {label} endpoint parity. BPB change {db:+.6f}, accuracy change {da:+.3f} percentage points."
        )
    out.extend(
        [
            "",
            "The renewed arm keeps activation steps fixed and changes only the rate schedule of new groups and optimizer grouping. Early activates all remaining blocks after step 512. The choices were informed by this development seed. No independent test or ordinary-initialization comparison was performed.",
            "",
            "[Protocol](../../small_local.md) · [Raw log](local.log) · [Job](local.json)",
        ]
    )
    return out


def report(root, graph):
    controls, growth, runs, job = matched(root, graph)
    ref = controls[12]
    out = graph_report(ref, runs) if graph else local_report(ref, growth, runs)
    out.extend(
        ["", f"API-attributed job cost USD {job['cost']:.6f} before promotions."]
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--graphs", action="store_true")
    args = ap.parse_args()
    print(report(args.root, args.graphs))
