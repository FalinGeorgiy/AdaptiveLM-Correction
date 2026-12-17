"""Contract tests for the physical model screen. These do not launch training."""

import unittest
from copy import deepcopy

import capacity_plan as p
from capacity_report import budget, crossing, select
from research import params


def trial(d, recipe):
    return dict(
        seed=p.DEV_SEED,
        depth=d,
        recipe=recipe,
        parameters=params(64, d),
        initial="x" * 64,
        order="a" * 64,
        fit_s=121.2,
        curve=[
            dict(
                step=i * p.CHECK,
                elapsed_s=i * 30.25,
                tokens=65536,
                accuracy=0.5,
                bpb=2 + abs(recipe - (0 if d == 4 else 3)) * 0.1,
            )
            for i in range(1, 5)
        ],
    )


class CapacityTests(unittest.TestCase):
    def test_select_independently_on_tune_only(self):
        grid = [trial(d, i) for i in range(4) for d in p.order(i)]
        self.assertEqual(select(grid), {4: 0, 8: 3})
        self.assertRaises(ValueError, select, grid[1:])
        grid[0]["test"] = {}
        self.assertRaises(ValueError, select, grid)
        del grid[0]["test"]
        grid[2]["order"] = "z" * 64
        self.assertRaises(ValueError, select, grid)

    def test_simultaneous_advantage_and_breaks(self):
        four = trial(4, 1)
        eight = trial(8, 3)
        pairs = deepcopy([(four, eight)]) + [deepcopy((four, eight)) for _ in range(3)]
        self.assertEqual(crossing(pairs), (512, []))
        pairs[1][1]["curve"][-1]["bpb"] = 8.1
        self.assertEqual(crossing(pairs), (512, [2048]))
        pairs[2][1]["curve"][0]["accuracy"] = 0.49
        self.assertEqual(crossing(pairs), (None, []))
        self.assertIn("1,536", budget(four))
