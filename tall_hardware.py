"""Rebuild synthetic hardware projections and reconcile actual long-run charges."""

import json
import sys
from pathlib import Path
from statistics import median

import tall_plan as t
from stream_report import require


def estimate(times):
    def predict(d):
        lo, hi = (2, 6) if d <= 6 else (6, 24)
        return times[lo] + (times[hi] - times[lo]) * (d - lo) / (hi - lo)

    full = t.N // t.PERIOD * t.PULSE + t.FINISH
    return sum(t.N * predict(int(d)) for d in t.FIXED) + 2 * (
        full * times[24] + (t.N - full) * times[2]
    )


def audit(root):
    prices = json.loads((root / "quotes.json").read_text())
    rows = []
    for name in ("a", "ada", "ls", "l", "amp"):
        meta = json.loads((root / f"speed-{name}.json").read_text())
        require(
            meta["name"] == "adaptive-tall-speed-" + name
            and meta["timeout"] == 120
            and 0 <= meta["cost"] < 0.1,
            "Bad hardware status",
        )
        rate = prices[meta["gpu"]]
        require(0 < rate < 2.1, "Unexpected price")
        source = (root / f"speed-{name}.log").read_text().strip().splitlines()
        if meta["state"] != "succeeded":
            rows.append((name, meta["gpu"], rate, None, None, meta["cost"]))
            continue
        require(
            source[-1] == "SMALL_OK" and meta["exit"] == 0, "Missing hardware marker"
        )
        (record,) = [
            json.loads(line[6:]) for line in source if line.startswith("SPEED ")
        ]
        _, params, seconds, forecast, peak = record
        times = {int(k): median(v) for k, v in seconds.items()}
        require(
            params == 32223360
            and peak > 0
            and all(len(v) == 3 and min(v) > 0 for v in seconds.values())
            and abs(estimate(times) - forecast) < 1e-6,
            "Timing mismatch",
        )
        rows.append((name, meta["gpu"], rate, times, forecast, meta["cost"]))
    return rows


def render(root):
    rows = audit(root)
    costs = [json.loads((root / f"{s}.json").read_text()) for s in t.SEEDS]
    paid = sum(j["cost"] for j in costs)
    probes = sum(row[-1] for row in rows)
    require(paid + probes <= 4.50, "Unexpected service charges")
    out = [
        "# Hardware screen and charged amounts",
        "",
        "The hardware screen used synthetic inputs at the exact training shape, BF16 and deterministic CUDA Graphs. For each tested depth it warmed up for 16 steps, then measured three groups of 32 updates. The table shows median milliseconds per update. No quality scores were collected on synthetic inputs.",
        "",
        "| GPU | Quoted USD/h | 2 layers ms | 6 layers ms | 24 layers ms | Estimated update seconds per seed | Estimated update USD per seed | Probe USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, gpu, rate, times, forecast, cost in rows:
        values = (
            "— | — | — | — | —"
            if times is None
            else " | ".join(f"{times[k] * 1000:.3f}" for k in (2, 6, 24))
            + f" | {forecast:.1f} | {forecast * rate / 3600:.4f}"
        )
        out.append(
            f"| [{gpu}](speed-{name}.log) | {rate:.3f} | {values} | {cost:.6f} |"
        )
    out += [
        "",
        "The projection interpolates the 2–6 and 6–24 layer times linearly and extrapolates one layer from 2–6. It weights each arm by its actual training schedule. It excludes data assembly, graph recording, ranking, checks and exports. The quoted rate was read before each submission. The most useful projection is the cost of each workload, since the lowest hourly price can still cost more per pass.",
        "",
        f"The training runs used {costs[0]['gpu']}. The three paired training allocations cost USD {paid:.6f}. Hardware probes cost USD {probes:.6f}. **Total USD {paid + probes:.6f}** before any promotions. All fees here use the provider's recorded allocation charges.",
        "",
        "[Measured training results](README.md) · [Quotes](quotes.json) · [Probe implementation](../../tall_speed.py)",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    print(render(Path(sys.argv[1])))
