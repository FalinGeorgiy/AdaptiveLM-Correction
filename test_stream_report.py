"""Contract tests for the CUDA studies using synthetic records."""

import contextlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import stream_plan as p
from depth_report import check
from stream_chart import chart
from stream_report import N, analyze, first, load, pass_rule, validate, work


def fixture(seed, arm, total=2048):
    n = {"full": 0, "grow": 3 * total // 4, "four": total}[arm]

    def score(i):
        return dict(bpb=4 - i / total * (1.6 if n else 1.5), accuracy=0.5, tokens=65536)

    curve = [
        dict(step=i, elapsed_s=2 + i * (0.01 if n else 0.02), **score(i))
        for i in range(0, total + 1, 128)
    ]
    duration = curve[-1]["elapsed_s"] + 0.01
    return dict(
        seed=seed,
        arm=arm,
        parameters=N,
        steps=total,
        short_steps=n,
        optimizer_steps=[total - n, total],
        initial_gap=0,
        transfer_gap=0 if arm == "grow" else None,
        setup_s=1,
        validation_s=2,
        peak_bytes=10,
        reserved_bytes=12,
        elapsed_s=duration,
        through_save_s=duration + 2,
        through_reload_s=duration + 3,
        checkpoint_bytes=4 * N + 30,
        curve=curve,
        reloaded_validation=score(total),
        train_nll=[1.0] * total,
        overflows=0,
        test=dict(score(total), tokens=131072),
        transfer=dict(score(total), tokens=131072),
        initial=f"{seed:064x}",
        order=f"{seed + 1:064x}",
        final=f"{seed + 2:064x}",
    )


class ReportTests(unittest.TestCase):
    def test_strict_gate_and_change_of_project(self):
        pairs = [(fixture(seed, "full"), fixture(seed, "grow")) for seed in p.SEEDS]
        _, _, bounds = analyze(pairs)
        self.assertTrue(pass_rule(bounds, True))
        self.assertFalse(pass_rule(dict(bounds, test_pp=-0.0001)))
        self.assertFalse(pass_rule(dict(bounds, speed=0)))
        self.assertFalse(pass_rule(dict(bounds, transfer_bpb=0.0001), True))
        self.assertTrue(pass_rule(dict(bounds, transfer_bpb=0.0001)))
        a, b = pairs[0]
        self.assertIsNone(first(a, 1))
        self.assertEqual(first(a, 2.50)["step"], 2048)
        self.assertLess(work(b), work(a))
        self.assertEqual(work(b, 0), 0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            chart(pairs)
        ET.fromstring(out.getvalue())

    def test_unmatched_raw_logs_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "manifest.json").write_text(json.dumps(dict(orders=p.ORDERS)))
            (root / "runs").mkdir()
            for s, arms in p.ORDERS.items():
                for arm in arms:
                    file = root / "runs" / f"{s}-{arm}.json"
                    r = fixture(int(s), arm)
                    file.write_text(json.dumps(r))
            self.assertEqual(len(load(root)[1]), 4)
            file.write_text(json.dumps(dict(r, initial="9" * 64)))
            self.assertRaises(ValueError, load, root)
            file.write_text(json.dumps(dict(r, order="9" * 64)))
            self.assertRaises(ValueError, load, root)
            file.unlink()
            self.assertRaises(ValueError, load, root)

    def test_transfer_and_checkpoint_fail_closed(self):
        r = fixture(123, "grow")
        validate(r, 123, "grow")
        self.assertRaises(ValueError, validate, dict(r, transfer_gap=0.01), 123, "grow")
        self.assertRaises(
            ValueError, validate, dict(r, optimizer_steps=[511, 2048]), 123, "grow"
        )
        self.assertRaises(
            ValueError, validate, dict(r, curve=r["curve"][1:]), 123, "grow"
        )
        z = fixture(927181, "grow", 4096)
        check(z, "grow")
        z["reloaded_validation"]["accuracy"] = 0.3
        self.assertRaises(ValueError, check, z, "grow")

    def test_control_remains_separate_from_main_pair(self):
        from depth_report import control, passed

        full = fixture(927181, "full", 4096)
        grow = fixture(927181, "grow", 4096)
        four = fixture(927181, "four", 4096)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "four"
            (folder / "runs").mkdir(parents=True)
            meta = dict(
                data="same",
                windows={},
                files={},
                public=True,
                torch="cpu",
                hardware="cpu",
                seed=927181,
                numpy="",
                cuda="",
            )
            (folder / "manifest.json").write_text(
                json.dumps(dict(meta, order=["four"]))
            )
            path = folder / "runs" / "927181-four.json"
            path.write_text(json.dumps(four))
            self.assertEqual(control(root, meta, grow)["short_steps"], 4096)
            path.write_text(json.dumps(dict(four, optimizer_steps=[1024, 4096])))
            self.assertRaises(ValueError, control, root, meta, grow)
            self.assertTrue(passed(full, grow))
            self.assertFalse(
                passed(full, dict(grow, through_reload_s=full["through_reload_s"]))
            )


class ForkReportTests(unittest.TestCase):
    def test_require_the_same_model_moments_and_score(self):
        from fork_report import ARMS, check, rules
        from fork_report import chart as fork_chart

        start = dict(bpb=2.0, accuracy=0.6, tokens=65536)

        def curve(first, last):
            return [
                dict(start, step=n, elapsed_s=float(n))
                for n in range(first, last + 1, 128)
            ]

        meta = dict(seed=638129, order=list(ARMS))
        runs = {
            "prefix": dict(
                curve=curve(128, 3072), state="a" * 64, final="b" * 64, overflows=0
            )
        }
        for i, k in enumerate(ARMS):
            runs[k] = dict(
                curve=curve(3200, 4096),
                start=dict(start),
                initial="b" * 64,
                state="a" * 64,
                final=str(i) * 64,
                overflows=0,
            )
        check(meta, runs)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fork_chart(runs)
        self.assertEqual(
            len(ET.fromstring(out.getvalue()).findall(".//{*}polyline")), 6
        )
        self.assertEqual(rules(runs), (False, True))
        runs["grow"]["curve"][0]["bpb"] = 2.05
        runs["four"]["curve"][-1]["accuracy"] = 0.7
        self.assertEqual(rules(runs), (True, False))
        for key in ("initial", "state"):
            with self.subTest(key=key):
                original = runs["ramp"][key]
                runs["ramp"][key] = "d" * 64
                self.assertRaises(ValueError, check, meta, runs)
                runs["ramp"][key] = original
        runs["ramp"]["start"]["bpb"] = 2.04
        self.assertRaises(ValueError, check, meta, runs)
