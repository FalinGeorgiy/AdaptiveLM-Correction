"""Regression checks for the three archived development jobs."""

import unittest
from pathlib import Path

from replay_depth_report import ARMS, SEEDS, depth_set


class DepthTests(unittest.TestCase):
    def test_graph_controls_and_discarded_probes(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                runs, _, same = depth_set(
                    Path(__file__).parent / "contexts" / "replay", seed
                )
                self.assertTrue(same)
                self.assertEqual(set(runs), set(ARMS))
                self.assertEqual(runs["fork"]["weights"], runs["four"]["weights"])
                self.assertEqual(runs["fork"]["discarded"], 129)
                self.assertEqual(runs["fork"]["changes"], [])
                self.assertGreater(runs["fork"]["probes"], 0)
                for name, r in runs.items():
                    self.assertEqual(bool(r["hit"]), name == "graph" and seed != 782903)
                    if name != "fork":
                        self.assertEqual(r["captures"], len(r["changes"]) + 1)
