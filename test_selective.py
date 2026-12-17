"""Offline checks for selective training schedules."""

import unittest

import selective_plan as p


class ScheduleTests(unittest.TestCase):
    def test_exact_counts(self):
        for arm in p.ARMS:
            for n in (6144, 1024):
                steps = [p.phase(arm, i, n) for i in range(1, n + 1)]
                counts = [sum(not f for _, f in steps)]
                counts.extend(
                    sum(d > k and (not f or k >= 10) for d, f in steps)
                    for k in range(12)
                )
                counts.append(n)
                self.assertEqual(p.counts(arm, n), counts)
                if arm in p.SELECTIVE:
                    self.assertEqual(p.evaluation_depth(arm), 12)
                    self.assertEqual(steps[-1][0], 12)

    def test_balanced_orders(self):
        for s in p.SEEDS:
            self.assertCountEqual(p.order(s), p.ARMS)
        for k in p.ARMS:
            self.assertEqual(sum(p.order(s).index(k) for s in p.SEEDS), 14)

    def test_matched_work(self):
        for period, avg in ((8, 5), (4, 6)):
            self.assertEqual(
                sum(p.phase(f"every{period}", i, 1024)[0] for i in range(1, 1025)),
                avg * 1024,
            )
