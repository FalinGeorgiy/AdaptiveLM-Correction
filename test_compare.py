"""Small input, pairing and privacy checks for local comparisons."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from compare import compare, prepare


class CompareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.files = {}
        for i, k in enumerate(("train", "valid", "test")):
            path = Path(temp.name) / f"private-{k}.cc"
            # Every file shares one row with the next file.
            path.write_bytes(
                b"".join(bytes([j]) * 129 for j in range(70 * i, 70 * i + 71))
            )
            self.files[k] = [path]

    def test_isolation_and_rounding(self):
        data = prepare(self.files, 70, 42)
        self.assertEqual(len(data["train"]), 64)
        self.assertEqual(len({bytes(r) for arr in data.values() for r in arr}), 204)
        self.assertNotIn(70, data["valid"][:, 0])
        self.assertNotIn(140, data["test"][:, 0])
        with self.assertRaises(ValueError):
            prepare(self.files, 63, 42)
        self.files["test"] = self.files["train"]
        with self.assertRaises(ValueError):
            prepare(self.files, 70, 42)

    def test_counterbalanced_orders_without_source_paths(self):
        def run(train, valid, mode, seed, cfg):
            return None, dict(
                base_init=str(seed),
                elapsed_s=1 if mode.startswith("grow") else 2,
                epochs=[dict(valid=dict(bpb=3), order=str(seed))],
            )

        data = prepare(self.files, 64, 42)
        with (
            patch("compare.fit", side_effect=run),
            patch("compare.evaluate", return_value=dict(bpb=3, accuracy=0.5)),
        ):
            result = compare(data, 42, True)
        a, b = result["trials"]
        self.assertEqual(a["order"], ["wide-auto", "grow-auto"])
        self.assertEqual(b["order"], a["order"][::-1])
        self.assertEqual(result["wins"], 2)
        self.assertNotIn("private-", json.dumps(result))

    def test_matched_schedule_uses_final_scores_and_full_size_target(self):
        def run(train, valid, mode, seed, **kw):
            wide = mode == "wide"
            self.assertTrue(kw["extended"])
            self.assertFalse(kw["scale_only"])
            return None, dict(
                order=str(seed),
                wide_hash=str(seed),
                prior_hash="fixed",
                steps=kw["steps"],
                elapsed_s=2 if wide else 1,
                curve=[
                    dict(wide=wide, bpb=2.8, step=0),
                    dict(wide=True, bpb=2.99 if wide else 3.01, step=kw["steps"]),
                ],
            )

        data = prepare(self.files, 64, 42)
        with (
            patch("compare.fit_schedule", side_effect=run),
            patch("compare.evaluate", return_value=dict(bpb=3, accuracy=0.5)),
        ):
            result = compare(data, 42, schedule="extended", epochs=5, target=3.0)
        a, b = result["trials"]
        self.assertEqual(a["order"], ["wide", "late"])
        self.assertEqual(b["order"], ["late", "wide"])
        self.assertEqual(result["wins"], 0)
        self.assertEqual(a["misses"], ["validation"])
        self.assertEqual(a["logs"]["wide"]["steps"], 10)
        self.assertEqual(a["logs"]["wide"]["first_full_width_hit"]["step"], 0)
        self.assertIsNone(a["logs"]["late"]["first_full_width_hit"])
        self.assertNotIn("private-", json.dumps(result))
        with self.assertRaises(ValueError):
            compare(data, 42, True, schedule="extended")
        with self.assertRaises(ValueError):
            compare(data, 42, schedule="extended", target=float("nan"))

    def test_recipes_use_different_priors_and_identical_scale(self):
        data = prepare(self.files, 64, 42)

        def run(train, valid, mode, seed, **kw):
            self.assertEqual(kw["extended"], mode == "late")
            self.assertEqual(kw["scale_only"], mode == "wide")
            return None, dict(
                wide_hash=str(seed),
                prior_hash=mode,
                order=str(seed),
                elapsed_s=2 if mode == "wide" else 1,
                curve=[dict(bpb=3)],
            )

        with (
            patch("compare.fit_schedule", side_effect=run),
            patch("compare.evaluate", return_value=dict(bpb=3, accuracy=0.5)),
        ):
            self.assertEqual(compare(data, 42, schedule="recipes")["wins"], 2)
