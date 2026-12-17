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


class ComparisonTests(unittest.TestCase):
    def runs(self):
        return {k: dict(hit=None, curve=[dict(bpb=1.6, accuracy=0.7)]) for k in p.ARMS}

    def test_strongest_eligible_reference_and_time_not_enough(self):
        from prefix_report import primary

        r = self.runs()
        r[p.GROW]["hit"] = dict(time=10)
        self.assertEqual(primary(r), (None, None, False))
        r["8"]["hit"] = dict(time=8)
        r["12"]["hit"] = dict(time=12)
        self.assertEqual(primary(r), ("8", 0.8, False))
        r["8"]["hit"] = None
        self.assertEqual(primary(r), ("12", 1.2, True))
        r[p.GROW]["curve"][0]["accuracy"] = 0.699
        self.assertEqual(primary(r), ("12", 1.2, False))
        r[p.GROW]["hit"] = None
        self.assertEqual(primary(r), ("12", None, False))

    def test_hold_last_only_and_empty_post_window(self):
        from prefix_report import clock_gap, intervals

        def seq(*pairs):
            return dict(
                curve=[
                    dict(elapsed=t, bpb=b, step=p.INTERVAL * (i + 1))
                    for i, (t, b) in enumerate(pairs)
                ]
            )

        runs = {
            "6": seq((1, 5), (3, 2), (4, 1)),
            "8": seq((1, 4), (2, 3), (7, 1)),
            p.GROW: seq((1.5, 4), (3.5, 1), (8, 1)),
        }
        args = runs, ("6", "8")
        self.assertEqual([x[2] for x in intervals(*args)], ["8", "8", "6", "6"])
        duration, gap, winners = clock_gap(*args)
        self.assertEqual((duration, gap, winners), (2.5, 0.6, {"8": 1.5, "6": 1.0}))
        runs[p.GROW]["curve"][-1]["step"] = 2304
        self.assertEqual(clock_gap(*args, post=True), (0.0, None, {}))
