"""Offline checks for dispatch counts and paired MoE decisions."""

import unittest

import moe_report as report
import moe_schedule as m
import selective_plan as p


class MoETests(unittest.TestCase):
    def test_orders_and_active_sizes(self):
        for seed in m.SEEDS:
            self.assertCountEqual(m.order(seed), m.ARMS)
        for k in m.ARMS:
            self.assertEqual(sum(m.order(s).index(k) for s in m.SEEDS), 18)
        self.assertEqual(m.size("M12"), (935040, 640128))
        self.assertEqual(m.size("D12"), (637824, 637824))
        self.assertEqual(m.size("Mevery8"), m.size("M12"))

    def test_router_moment_and_token_accounting(self):
        rows = [
            [[n * m.BATCH * 128, 0, 0, 0], 0.1] for n in p.counts("every8", m.N)[1:-1]
        ]
        report.verify_stats("Mevery8", rows)
        rows[-1][0][0] -= 1
        with self.assertRaises(ValueError):
            report.verify_stats("Mevery8", rows)
        rows[-1][0][0] += 1
        rows[-1][1] = 0
        with self.assertRaises(ValueError):
            report.verify_stats("Mevery8", rows)

    def test_hybrid_must_beat_both_references(self):
        r = {k: dict(total=10, accuracy=0.6) for k in m.ARMS}
        r["M12"] = dict(total=5, accuracy=0.57)
        r["Mevery8"] = dict(total=6, accuracy=0.58)
        self.assertTrue(report.ok(r, "Mevery8"))
        self.assertFalse(report.wins(r))
        r["M12"]["total"] = 9
        self.assertTrue(report.wins(r))
        r["D5"]["total"] = 6
        self.assertFalse(report.wins(r))
        r["D5"]["accuracy"] = 0.61
        self.assertFalse(report.ok(r, "Mevery8"))
        self.assertFalse(report.wins(r))
