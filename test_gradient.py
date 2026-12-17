"""Small deterministic tests of the gradient routing policy."""

import unittest
from collections import Counter

import gradient_plan as g


class PlanTests(unittest.TestCase):
    def test_sizes_and_order(self):
        for size in g.SIZES:
            for seed in g.SEEDS:
                self.assertCountEqual(
                    g.order(size, seed), g.fixed(size) + ("prefix", "grad")
                )
            self.assertEqual(g.order(size, g.SEEDS[0]), g.order(size, g.SEEDS[1])[::-1])
        self.assertEqual(g.param_count("code", 12), 297344256)

    def test_identical_work(self):
        for size, (_, depth, _, n, k, *_) in g.SIZES.items():
            choice = g.select(list(range(depth)), k)
            self.assertEqual(choice, (0, *range(depth - k + 1, depth)))
            for arm in g.fixed(size) + ("grad", "prefix"):
                work = Counter()
                for a in range(0, n, g.PERIOD):
                    pos = a
                    for i, j, route in g.segments(size, arm, a, choice):
                        self.assertEqual(i, pos)
                        self.assertLess(i, j)
                        work[len(route)] += j - i
                        pos = j
                    self.assertEqual(pos, a + g.PERIOD)
                self.assertEqual(sum(work.values()), n)
                if arm.isdigit():
                    self.assertEqual(work[int(arm)], n)
                else:
                    self.assertEqual(work[depth], n // g.PERIOD * g.PULSE + g.FINISH)
                    self.assertEqual(route, tuple(range(depth)))

    def test_bad_values_and_ties(self):
        self.assertEqual(g.select([0.0, 0.5, 0.5, 0.5], 2), (0, 1))
        with self.assertRaises(ValueError):
            g.select([1.0, float("nan")], 2)
