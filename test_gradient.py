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


class AuditTests(unittest.TestCase):
    def test_quality_floor_and_joint_time_are_distinct(self):
        from gradient_report import best, fastest_hit, win

        runs = {
            "1": dict(accuracy=0.379, total=3.0, target=2.5),
            "2": dict(accuracy=0.38, total=5.0, target=None),
            "6": dict(accuracy=0.40, total=8.0, target=4.5),
            "grad": dict(accuracy=0.381, total=4.0, target=None),
        }
        self.assertEqual(best(runs), "2")
        self.assertEqual(fastest_hit(runs), "1")
        self.assertTrue(win(runs))
        runs["grad"]["total"] = 5.0
        self.assertFalse(win(runs))
        runs["grad"]["total"] = 2.0
        runs["grad"]["accuracy"] = 0.37999
        self.assertFalse(win(runs))
        self.assertTrue(g.target("code", 2.55, 0.38))
        self.assertFalse(g.target("code", 2.55, 0.37999))
        self.assertFalse(g.target("code", 2.551, 0.38))

    def test_reconstruct_selected_masks_and_counts(self):
        from gradient_report import parse_arm

        n = 2048
        base = "a" * 64
        rows = [["start", "grad", base, g.param_count("billion", 20), 1.0]]
        for j in range(1, 9):
            sha = {4: "b" * 64, 8: "c" * 64}.get(j)
            rows.append(
                [
                    "point",
                    "grad",
                    256 * j,
                    2.4,
                    0.4,
                    2.0 * j,
                    3.0 * j + 1,
                    3.0 * j + 1.5,
                    sha,
                    [0, 19],
                    list(range(20)),
                ]
            )
        rows.append(
            [
                "end",
                "grad",
                [n] + [256] * 18 + [n],
                [[list(range(20)), 256, 1], [[0, 19], 1792, 1]],
                1024,
                26.0,
            ]
        )

        def audit():
            return parse_arm(iter(rows), "billion", "grad", base)

        self.assertEqual(audit()["target"], 13.5)
        rows[1][9] = [0, 2]
        with self.assertRaises(ValueError):
            audit()
        rows[1][9] = [0, 19]
        rows[-1][2][2] += 1
        with self.assertRaises(ValueError):
            audit()
