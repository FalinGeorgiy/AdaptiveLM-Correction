"""Offline checks for the matched three-epoch reports."""

import copy
import unittest
from pathlib import Path

from horizon_report import check_run, first_hit, load, paired, passed


class ReportTests(unittest.TestCase):
    def test_strict_gate_and_threshold(self):
        self.assertTrue(passed(1.001, 0, 0, 0))
        for args in [
            (1, 0, 0, 0),
            (2, 0.0001, 0, 0),
            (2, 0, 0.0001, 0),
            (2, 0, 0, -0.0001),
        ]:
            self.assertFalse(passed(*args))
        curve = [
            dict(step=i, wide=w, bpb=loss)
            for i, w, loss in (
                (0, False, 2.4),
                (8, False, 2.5),
                (16, True, 2.7),
                (24, True, 2.6),
            )
        ]
        self.assertIsNone(first_hit(dict(curve=curve), 2.59))
        self.assertEqual(first_hit(dict(curve=curve), 2.6)["step"], 24)
        curve[0]["wide"] = True
        self.assertEqual(first_hit(dict(curve=curve), 2.6)["step"], 0)

    def test_logs_check_width_order_test_and_calibration(self):
        root = Path(__file__).parent / "contexts" / "horizon"
        _, blocks, choice, screen = load(root, False)
        self.assertEqual(choice, "middle")
        self.assertEqual(paired(blocks, choice)[2:], (0, False))
        trial = copy.deepcopy(blocks[0][choice])

        def check():
            check_run(trial, trial["seed"], choice, "confirm")

        trial["curve"][6]["wide"] = True
        self.assertRaises(ValueError, check)
        trial["curve"][6]["wide"] = False
        trial["calibration"].pop()
        self.assertRaises(ValueError, check)
        s = screen["wide"]
        s["test"] = {}
        self.assertRaises(ValueError, check_run, s, s["seed"], "wide", "screen")

    def test_round_trip_accepts_only_full_size_unchanged_validation(self):
        from checkpoint_check import verify

        root = Path(__file__).parent / "contexts" / "horizon"
        r = load(root, False)[1][0]["wide"]
        scores = r["curve"][-1]
        verify(r, scores)
        with self.assertRaises(ValueError):
            verify(r, dict(scores, accuracy=0))
        with self.assertRaises(ValueError):
            verify(r, dict(scores, bpb=scores["bpb"] + 0.00001))
        with self.assertRaises(ValueError):
            verify(dict(r, parameters=100), scores)

    def test_matched_eight_byte_control_has_no_eligible_target(self):
        root = Path(__file__).parent / "contexts" / "horizon"
        meta, blocks, choice, _ = load(root, True)
        self.assertEqual(choice, "late")
        for b in blocks:
            self.assertEqual(first_hit(b["wide"], meta["target"])["step"], 8)
            self.assertIsNone(first_hit(b["late"], meta["target"]))
            self.assertIsNone(first_hit(b["compact"], meta["target"]))
            self.assertLess(
                b["late"]["test"]["accuracy"], b["wide"]["test"]["accuracy"]
            )
        self.assertEqual(paired(blocks, choice)[2:], (0, False))

    def test_trial_ledger_distinguishes_unmeasured_tests_and_misses(self):
        from horizon_export import rows

        root = Path(__file__).parent / "contexts" / "horizon"
        data = list(rows(root))
        self.assertEqual(len(data), 35)
        self.assertEqual(len({x["log"] for x in data}), 35)
        self.assertEqual(sum(r["test_bpb"] is None for r in data), 7)
        self.assertEqual(sum(r["through_reload_eval_s"] is not None for r in data), 2)
        for r in data:
            self.assertEqual(r["compact_steps"] + r["wide_steps"], r["steps"])
            if r["phase"] == "extended" and r["mode"] == "late":
                self.assertIsNone(r["first_wide_hit_s"])
                self.assertEqual(r["target_bpb"], 2.590)
            if r["phase"] == "recipes":
                self.assertEqual(r["output_multiplier"], 0.8)
                self.assertEqual(r["history_bytes"], 8 if r["mode"] == "late" else 4)
