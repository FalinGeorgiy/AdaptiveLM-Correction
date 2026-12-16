"""Regression tests for the quality gates, paired timers and recorded evidence."""

import unittest
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree

from analyze import read
from count_plot import chart
from count_report import analyze, pair

ROOT = Path(__file__).parent / "counts"


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.full = read(ROOT / "runs/671-full.json")
        self.count = read(ROOT / "runs/671-count.json")

    def test_candidate_pays_for_all_epochs(self):
        s = pair(self.full, self.count, 671, "a")
        self.assertEqual(s["count_seconds"], self.count["elapsed_s"])
        self.assertEqual(
            s["hit_seconds"], self.full["epochs"][s["hit_epoch"] - 1]["elapsed_s"]
        )
        self.assertEqual(s["ratio"], s["hit_seconds"] / s["count_seconds"])
        equal = deepcopy(self.count)
        equal["elapsed_s"] = s["hit_seconds"]
        self.assertFalse(pair(self.full, equal, 671, "a")["passed"])

    def test_no_loss_tolerance(self):
        for key, direction in (("accuracy", -1), ("bpb", 1)):
            candidate = deepcopy(self.count)
            candidate["test"][key] = self.full["test"][key] + direction * 1e-8
            self.assertFalse(pair(self.full, candidate, 671, "a")["passed"])
        self.count["epochs"][-1]["valid"]["bpb"] = (
            min(x["valid"]["bpb"] for x in self.full["epochs"]) + 1e-8
        )
        self.assertFalse(pair(self.full, self.count, 671, "a")["passed"])

    def test_bad_pair_or_invalid_score(self):
        item = deepcopy(self.count)
        item["epochs"][0]["order"] = "changed"
        with self.assertRaises(ValueError):
            pair(self.full, item, 671, "a")
        self.count["test"]["bpb"] = float("nan")
        with self.assertRaises(ValueError):
            pair(self.full, self.count, 671, "a")

    def test_repeat_is_separate_and_chart_is_valid_xml(self):
        s = analyze(ROOT)
        for data in s.values():
            self.assertEqual(len(data["rows"]), 4)
            self.assertEqual(data["repeat"]["seed"], data["rows"][-1]["seed"])
        self.assertTrue(ElementTree.fromstring(chart(s)).tag.endswith("svg"))
