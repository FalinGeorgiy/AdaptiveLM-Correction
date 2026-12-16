"""Protect the replication design, numerical checks and direction of comparisons."""

import math
import unittest

from growth_report import check_run, paired
from research import (
    LARGE,
    SMALL,
    check_replication,
    collect,
    contrasts,
    interval,
    interventions,
    params,
    pareto,
    randomization,
    read,
    summarize,
)


class AnalysisTests(unittest.TestCase):
    def test_timing_randomization(self):
        order = [True, False] * 5
        self.assertAlmostEqual(randomization([1] * 10, order), 2 / 252)
        self.assertEqual(randomization([0] * 10, order), 1)
        with self.assertRaises(ValueError):
            randomization([1] * 10, [True] * 10)

    def test_small_samples(self):
        self.assertIsNone(interval([1])["t_low"])
        result = interval([1, 3])
        self.assertEqual((result["boot_low"], result["boot_high"]), (1, 3))
        self.assertAlmostEqual(result["t_high"], 14.706205)
        self.assertAlmostEqual(interval([0, math.log(4)], True)["estimate"], 2)
        self.assertEqual(
            pareto([dict(x=1, y=4), dict(x=2, y=2), dict(x=3, y=2)], ("x", "y")),
            [1, 1, 0],
        )

    def test_transfer_checks(self):
        baseline = read("contexts/growth/runs/791-wide.json")
        r = read("contexts/growth/runs/791-grow.json")
        check_run(r, "grow", 791, baseline)
        self.assertFalse(paired(baseline, r)["misses"])
        r["test"]["accuracy"] = baseline["test"]["accuracy"] - 1 / 16384
        self.assertIn("accuracy", paired(baseline, r)["misses"])
        r["max_logit_gap"] = 0.1
        with self.assertRaises(ValueError):
            check_run(r, "grow", 791, baseline)

    def test_replication(self):
        from replication import ORDERS

        self.assertEqual(read("contexts/replication/manifest.json")["orders"], ORDERS)
        first = next(iter(ORDERS))
        block = [
            (None, None, read(f"contexts/replication/runs/{first}-{arm}.json"))
            for arm in ORDERS[first]
        ]
        check_replication(block)
        block[0][2]["epochs"][0]["order"] = "changed"
        with self.assertRaises(ValueError):
            check_replication(block)

    def test_reconstruct(self):
        self.assertEqual((params(128, 6), params(768, 16)), (SMALL, LARGE))
        rows, _ = collect()
        self.assertEqual(len(rows), 224)
        self.assertEqual(len(interventions()), 20)
        block = [r for r in rows if r["study"] == "contexts/replication"]
        pairs, stats = contrasts(block)
        main = [r for r in pairs if r["candidate"] == "grow"]
        self.assertEqual(len(main), 10)
        self.assertEqual(sum(r["strict"] for r in main), 0)
        self.assertEqual(sum(r["delta_valid"] > 0 for r in main), 9)
        self.assertEqual(
            [x["arm"] for x in summarize(block) if not x["pareto_seconds"]], ["grow"]
        )
        self.assertEqual(sum(t["randomization_p"] is not None for t in stats), 1)
