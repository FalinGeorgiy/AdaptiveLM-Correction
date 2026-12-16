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
