"""Protect run order, eligibility and exact threshold semantics."""

import unittest

import prefix_protocol as p


class ProtocolTests(unittest.TestCase):
    def test_orders(self):
        for seed in p.SEEDS:
            self.assertCountEqual(p.order(seed), p.ARMS)
        for arm in p.ARMS:
            self.assertEqual(sum(p.order(s).index(arm) for s in p.SEEDS), 10)
        with self.assertRaises(ValueError):
            p.order(782903)

    def test_joint_rule(self):
        self.assertEqual(p.depth(p.GROW, 2048), 8)
        self.assertEqual(p.depth(p.GROW, 2049), 12)
        self.assertFalse(p.meets(p.GROW, 2048, 1.64, 0.70))
        for arm in p.ARMS:
            self.assertTrue(p.meets(arm, 2304, 1.65, 0.69))
            self.assertFalse(p.meets(arm, 2304, 1.650001, 0.72))
            self.assertFalse(p.meets(arm, 2304, 1.5, 0.689999))
        self.assertTrue(p.meets("8", 2048, 1.64, 0.70))
