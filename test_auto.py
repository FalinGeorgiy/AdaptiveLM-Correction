"""Contract checks for the online protocol and its derived claims."""

import contextlib
import csv
import io
import unittest
import xml.etree.ElementTree as ET

import auto_plan as p
from auto_chart import draw
from auto_report import SOURCES, compute, export, first, render, verify, wins
from research import params


def fixture(size):
    shape = p.SHAPES[size]
    width, depth = shape
    order = p.ORDER if size == "114M" else p.ORDER[::-1]
    meta = dict(
        size=size,
        shape=shape,
        order=order,
        seed=p.SEED,
        sources=dict.fromkeys(SOURCES),
        hashes=dict.fromkeys(("train", "signal", "test", "watch")),
        hardware="CPU",
        torch="test",
        cuda="test",
        python="test",
        numpy="test",
    )

    def score(bpb, n):
        return dict(tokens=n, accuracy=0.5, bpb=bpb)

    runs = {}
    n = params(width, depth)
    for k, t in (("auto", 2304), ("four", p.STEPS), ("full", 0)):
        curve = []
        for i in range(0, p.STEPS + 1, p.CHECK):
            curve.append(
                dict(
                    step=i,
                    active=p.SHORT if i <= t else depth,
                    elapsed_s=i / 1000 + 0.1,
                    train_nll=1.1 if i else None,
                    signal=score(2 - i / 30000, 32768),
                    watch=score(2 - i / 10000, 65536),
                )
            )
        runs[k] = dict(
            arm=k,
            initial="0" * 64,
            final="1" * 64,
            seed=p.SEED,
            short=t,
            parameters=n,
            curve=curve,
            peak=4 * n,
            checkpoint_bytes=4 * n + 100,
            overflows=0,
            fit_s=9,
            write_s=10,
            total_s=11 if k == "auto" else 12,
            test=score(1.40, 262144),
        )
    return meta, runs


class OnlineReportTests(unittest.TestCase):
    def test_controller_cannot_read_other_curves(self):
        meta, runs = fixture("114M")
        for r in runs.values():
            r["test"]["bpb"] = 9.0
            for row in r["curve"][1:]:
                row["watch"]["bpb"] = 0.2
        verify(meta, runs)
        self.assertEqual(p.switch_at(runs["auto"]["curve"]), 2304)
        self.assertEqual(first(runs["auto"], 16)["step"], 2560)
        self.assertIsNone(first(runs["four"], 16))
        self.assertTrue(wins(runs["auto"], runs["full"]))
        runs["auto"]["test"]["accuracy"] -= 0.00001
        self.assertFalse(wins(runs["auto"], runs["full"]))

    def test_never_growing_cannot_pass(self):
        meta, runs = fixture("303M")
        auto = runs["auto"]
        for v in auto["curve"]:
            v["signal"]["bpb"] = 2 - v["step"] / 5000
            v["active"] = 4
        auto["short"] = p.STEPS
        verify(meta, runs)
        self.assertFalse(wins(auto, runs["full"]))
        self.assertIsNone(first(auto, 24))

    def test_incomplete_or_unmatched_runs_fail_closed(self):
        for key, bad in (
            ("initial", "2" * 64),
            ("parameters", 0),
            ("short", 0),
            ("total_s", 9),
            ("seed", 0),
        ):
            meta, runs = fixture("303M")
            runs["auto"][key] = bad
            self.assertRaises(ValueError, verify, meta, runs)
        meta, runs = fixture("114M")
        runs["four"]["curve"].pop()
        self.assertRaises(ValueError, verify, meta, runs)
        meta, runs = fixture("114M")
        runs["auto"]["curve"][2]["active"] = 16
        self.assertRaises(ValueError, verify, meta, runs)

    def test_artifacts_for_both_sizes(self):
        for size in p.SHAPES:
            meta, runs = fixture(size)
            verify(meta, runs)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                render(meta, runs)
            self.assertIn("Auto vs full passed", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as out:
                export(runs)
            self.assertEqual(len(list(csv.reader(io.StringIO(out.getvalue())))), 100)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                draw(meta, runs)
            self.assertEqual(
                len(ET.fromstring(out.getvalue()).findall(".//{*}polyline")), 8
            )
            self.assertLess(compute(*meta["shape"], 2304), compute(*meta["shape"], 0))
