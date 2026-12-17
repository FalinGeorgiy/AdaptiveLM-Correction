"""Reproduce the published reports with the Python standard library."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
MANIFEST = ROOT / "SHA256SUMS"


def update():
    """Regenerate checksums for tracked files, excluding the manifest itself."""
    paths = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    lines = []
    for name in sorted(p for p in paths if p and p != MANIFEST.name):
        sha = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        lines.append(f"{sha}  {name}\n")
    MANIFEST.write_text("".join(lines))


def rebuild():
    for line in MANIFEST.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch for {name}")
    subprocess.run([sys.executable, "research.py", "--check"], cwd=ROOT, check=True)
    commands = {
        "contexts/tall/README.md": ["tall_report.py", "contexts/tall"],
        "contexts/tall/long.csv": ["tall_report.py", "contexts/tall", "--csv", "curve"],
        "contexts/tall/long-routes.csv": [
            "tall_report.py",
            "contexts/tall",
            "--csv",
            "routes",
        ],
        "contexts/tall/long.svg": ["tall_chart.py", "contexts/tall"],
        "contexts/tall/hardware.md": ["tall_hardware.py", "contexts/tall"],
        "contexts/tall/efficiency.md": ["tall_efficiency.py", "contexts/tall"],
        "contexts/tall/tolerance.md": ["tall_tolerance.py", "contexts/tall"],
        "contexts/tall/depth.md": ["tall_depth.py", "contexts/tall"],
        "contexts/gradient/cost.md": ["gradient_cost.py", "contexts/gradient"],
        "contexts/gradient/billion.md": [
            "gradient_report.py",
            "contexts/gradient",
            "billion",
        ],
        "contexts/gradient/billion.svg": [
            "gradient_chart.py",
            "contexts/gradient",
            "billion",
        ],
        "contexts/gradient/billion.csv": [
            "gradient_report.py",
            "contexts/gradient",
            "billion",
            "--csv",
            "curve",
        ],
        "contexts/gradient/billion-routes.csv": [
            "gradient_report.py",
            "contexts/gradient",
            "billion",
            "--csv",
            "routes",
        ],
        "contexts/gradient/code.md": [
            "gradient_report.py",
            "contexts/gradient",
            "code",
        ],
        "contexts/gradient/code.svg": [
            "gradient_chart.py",
            "contexts/gradient",
            "code",
        ],
        "contexts/gradient/code.csv": [
            "gradient_report.py",
            "contexts/gradient",
            "code",
            "--csv",
            "curve",
        ],
        "contexts/gradient/code-routes.csv": [
            "gradient_report.py",
            "contexts/gradient",
            "code",
            "--csv",
            "routes",
        ],
        "contexts/gradient/pilot.md": [
            "gradient_report.py",
            "contexts/gradient",
            "pilot",
        ],
        "contexts/gradient/pilot.svg": [
            "gradient_chart.py",
            "contexts/gradient",
            "pilot",
        ],
        "contexts/gradient/pilot.csv": [
            "gradient_report.py",
            "contexts/gradient",
            "pilot",
            "--csv",
            "curve",
        ],
        "contexts/gradient/pilot-routes.csv": [
            "gradient_report.py",
            "contexts/gradient",
            "pilot",
            "--csv",
            "routes",
        ],
        "contexts/selective/cost.md": ["selective_cost.py", "contexts/selective"],
        "contexts/selective/tokens.md": [
            "selective_report.py",
            "contexts/selective",
            "tokens",
        ],
        "contexts/selective/tokens.csv": [
            "selective_report.py",
            "contexts/selective",
            "tokens",
            "--csv",
        ],
        "contexts/selective/tokens.svg": [
            "selective_chart.py",
            "contexts/selective",
            "tokens",
        ],
        "contexts/selective/mixture.md": ["moe_report.py", "contexts/selective"],
        "contexts/selective/mixture.csv": [
            "moe_report.py",
            "contexts/selective",
            "--csv",
            "curve",
        ],
        "contexts/selective/loads.csv": [
            "moe_report.py",
            "contexts/selective",
            "--csv",
            "loads",
        ],
        "contexts/selective/mixture.svg": ["moe_chart.py", "contexts/selective"],
        "contexts/selective/small.md": [
            "selective_report.py",
            "contexts/selective",
            "small",
        ],
        "contexts/selective/small.svg": [
            "selective_chart.py",
            "contexts/selective",
            "small",
        ],
        "contexts/selective/small.csv": [
            "selective_report.py",
            "contexts/selective",
            "small",
            "--csv",
        ],
        "contexts/prefix/README.md": ["prefix_report.py", "contexts/prefix"],
        "contexts/prefix/prefix.csv": ["prefix_report.py", "contexts/prefix", "--csv"],
        "contexts/prefix/prefix.svg": ["prefix_chart.py", "contexts/prefix"],
        "contexts/prefix/tolerance.md": ["prefix_tolerance.py", "contexts/prefix"],
        "contexts/prefix/attention.md": ["attention_report.py", "contexts/prefix"],
        "contexts/replay/scale.md": ["replay_scale_report.py", "contexts/replay"],
        "contexts/replay/scale.svg": ["replay_scale_chart.py", "contexts/replay"],
        "contexts/replay/depth.md": ["replay_depth_report.py", "contexts/replay"],
        "contexts/replay/depth.svg": ["replay_chart.py", "contexts/replay", "--depth"],
        "contexts/replay/README.md": ["replay_report.py", "contexts/replay"],
        "contexts/replay/pairs.svg": ["replay_chart.py", "contexts/replay"],
        "contexts/small/graphs.md": ["small_compare.py", "contexts/small", "--graphs"],
        "contexts/small/graphs.svg": ["small_chart.py", "contexts/small", "--graphs"],
        "contexts/small/local.md": ["small_compare.py", "contexts/small"],
        "contexts/small/growth.md": ["small_horizon_report.py", "contexts/small"],
        "contexts/small/growth.svg": ["small_chart.py", "contexts/small", "--growth"],
        "contexts/small/forks.md": ["small_fork_report.py", "contexts/small"],
        "contexts/small/depths.md": ["small_frontier.py", "contexts/small"],
        "contexts/small/depths.svg": ["small_chart.py", "contexts/small"],
        "contexts/small/frontier.csv": ["small_frontier.py", "contexts/small", "--csv"],
        "contexts/small/README.md": ["small_report.py", "contexts/small/run.log"],
        "contexts/small/curves.svg": ["small_chart.py", "contexts/small/run.log"],
        "contexts/small/budget.md": ["small_budget.py", "contexts/small/run.log"],
        "contexts/online114/README.md": ["auto_report.py", "contexts/online114"],
        "contexts/online114/curve.csv": [
            "auto_report.py",
            "contexts/online114",
            "--csv",
        ],
        "contexts/online114/comparison.svg": [
            "auto_report.py",
            "contexts/online114",
            "--svg",
        ],
        "contexts/fork/comparison.svg": ["fork_report.py", "contexts/fork", "--svg"],
        "contexts/fork/README.md": ["fork_report.py", "contexts/fork"],
        "contexts/depth/README.md": ["depth_report.py", "contexts/depth"],
        "contexts/stream/README.md": ["stream_report.py", "contexts/stream"],
        "contexts/stream/runs.csv": ["stream_report.py", "contexts/stream", "--csv"],
        "contexts/stream/comparison.svg": [
            "stream_report.py",
            "contexts/stream",
            "--svg",
        ],
        "contexts/horizon/runs.csv": ["horizon_export.py", "contexts/horizon"],
        "contexts/horizon/checkpoint.md": [
            "horizon_export.py",
            "contexts/horizon",
            "--checkpoint",
        ],
        "contexts/horizon/recipes.md": [
            "horizon_report.py",
            "contexts/horizon",
            "--recipes",
        ],
        "contexts/horizon/recipes.svg": [
            "horizon_report.py",
            "contexts/horizon",
            "--recipes",
            "--svg",
        ],
        "contexts/horizon/extended.md": [
            "horizon_report.py",
            "contexts/horizon",
            "--extended",
        ],
        "contexts/horizon/extended.svg": [
            "horizon_report.py",
            "contexts/horizon",
            "--extended",
            "--svg",
        ],
        "contexts/horizon/README.md": ["horizon_report.py", "contexts/horizon"],
        "contexts/horizon/comparison.svg": [
            "horizon_report.py",
            "contexts/horizon",
            "--svg",
        ],
        "contexts/growth/README.md": ["growth_report.py", "contexts/growth"],
        "contexts/growth/comparison.svg": [
            "growth_report.py",
            "contexts/growth",
            "--svg",
        ],
        "contexts/optimizers/README.md": ["optimizer_report.py", "contexts/optimizers"],
        "contexts/optimizers/comparison.svg": [
            "optimizer_report.py",
            "contexts/optimizers",
            "--svg",
        ],
        "contexts/t4/README.md": ["context_report.py", "contexts/t4"],
        "contexts/m1/README.md": ["context_report.py", "contexts/m1"],
        "contexts/wide/README.md": ["context_report.py", "contexts/wide", "--wide"],
        "contexts/transfer.md": ["transfer_report.py", "contexts"],
        "counts/README.md": ["count_report.py", "counts"],
        "counts/comparison.svg": ["count_report.py", "counts", "--svg"],
        "results/summary.json": ["analyze.py", "results"],
        "delayed/summary.json": ["analyze.py", "delayed"],
        "sampling/README.md": ["sampling_report.py", "sampling"],
        "sampling/cost.svg": ["sampling_report.py", "sampling", "--svg"],
    }
    for path, args in commands.items():
        rebuilt = subprocess.check_output([sys.executable, *args], cwd=ROOT)
        if rebuilt != (ROOT / path).read_bytes():
            raise ValueError(f"Rebuild mismatch for {path}")
        print("Verified", path)
    with tempfile.TemporaryDirectory() as temp:
        report = Path(temp) / "report.html"
        subprocess.run(
            [sys.executable, "render.py", "results", "delayed", report],
            cwd=ROOT,
            check=True,
        )
        if report.read_bytes() != (ROOT / "report.html").read_bytes():
            raise ValueError("Rebuild mismatch for report.html")
        print("Verified report.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--update-checksums",
        action="store_true",
        help="Update checksums for tracked files in a Git clone before verification",
    )
    if p.parse_args().update_checksums:
        update()
    rebuild()
