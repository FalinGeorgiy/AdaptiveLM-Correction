"""Cross-check archived measurements and detect broken pairings."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze import read
from context_report import compare
from optimizer_design import ARMS
from optimizer_report import check_pairing
from transfer_report import markdown

ROOT = Path(__file__).parent
STUDIES = ROOT / "contexts"


class StudyTests(unittest.TestCase):
    def test_matched_datasets(self):
        ref = read(STUDIES / "t4" / "manifest.json")
        m1 = read(STUDIES / "m1" / "manifest.json")
        for field in ("configs", "datasets", "orders", "sources"):
            self.assertEqual(ref[field], m1[field])
        for name in ("wide", "optimizers"):
            meta = read(STUDIES / name / "manifest.json")
            for field in ("hardware", "device", "datasets"):
                self.assertEqual(meta[field], ref[field])

    def test_reject_swapped_batches_or_weights(self):
        def trial():
            return {
                arm: read(STUDIES / "optimizers" / "runs" / f"751-{arm}.json")
                for arm in ARMS
            }

        check_pairing(trial(), 751)
        for key in ("order", "start", "base_init"):
            logs = trial()
            x = logs["adaptive-muon"]
            if key == "order":
                x = x["epochs"][0]
            x[key] = "mismatched"
            with self.assertRaises(ValueError):
                check_pairing(logs, 751)

    def test_strict_accuracy(self):
        ref = read(STUDIES / "t4" / "runs" / "711-count.json")
        candidate = read(STUDIES / "t4" / "runs" / "711-context.json")
        self.assertTrue(compare(candidate, ref)["passed"])
        candidate["test"]["accuracy"] = ref["test"]["accuracy"] - 1 / 16384
        self.assertFalse(compare(candidate, ref)["passed"])

    def test_reject_selection_on_test(self):
        def changed(path):
            result = read(path)
            if path.name == "transfer.json":
                result["selected"] = 0.4
                for split in result["splits"].values():
                    split["test"][-1]["mix"] = 0.4
            return result

        with (
            patch("transfer_report.read", side_effect=changed),
            self.assertRaisesRegex(ValueError, "validation"),
        ):
            markdown(STUDIES)

    def test_colab_cells(self):
        notebook = json.loads((ROOT / "colab.ipynb").read_text())
        self.assertEqual(notebook["metadata"]["accelerator"], "GPU")
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), cell["id"], "exec")
