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


class ToleranceTests(unittest.TestCase):
    def runs(self):
        return {
            k: dict(
                hit=None,
                total=10 * int(k) if k != p.GROW else 110,
                curve=[
                    dict(
                        bpb=1.6, accuracy=0.66, depth=p.depth(k, p.STEPS), elapsed=15.0
                    )
                ],
            )
            for k in p.ARMS
        }

    def test_reference_is_fixed_and_pp_are_absolute(self):
        from prefix_tolerance import best_endpoint, eligible, fastest_fixed

        r = self.runs()
        r["10"]["curve"][0]["accuracy"] = 0.70
        r[p.GROW]["curve"][0]["accuracy"] = 0.72
        r["6"]["curve"][0].update(accuracy=0.68, bpb=1.71)
        r["4"]["curve"][0]["accuracy"] = 0.67999
        self.assertEqual(best_endpoint(r), "10")
        self.assertEqual(fastest_fixed(r), "6")
        self.assertTrue(eligible(r, "6"))
        self.assertFalse(eligible(r, "4"))

    def test_observed_is_not_assumed_saved(self):
        from prefix_tolerance import observed_time, verified

        r = self.runs()
        r[p.GROW]["curve"][:0] = [
            dict(depth=8, bpb=1.6, accuracy=0.70, elapsed=7.0),
            dict(depth=12, bpb=1.65, accuracy=0.67, elapsed=10.0),
        ]
        self.assertEqual(observed_time(r, p.GROW), 10.0)
        self.assertIsNone(verified(r, p.GROW))
        r[p.GROW]["curve"][-1].update(accuracy=0.68)
        self.assertEqual(verified(r, p.GROW), 110.0)
        r[p.GROW]["hit"] = dict(time=14.0)
        self.assertEqual(verified(r, p.GROW), 14.0)


class ArchiveTests(unittest.TestCase):
    def test_strict_verification_rejects_missing_or_spurious_hit(self):
        import json
        from pathlib import Path

        from prefix_report import parse_arm

        source = (
            Path(__file__).parent / "contexts" / "prefix" / f"prefix-{p.SEEDS[0]}.log"
        )
        rows = [
            json.loads(line[2:])
            for line in source.read_text().splitlines()
            if line.startswith("P ")
        ]
        arm = [r for r in rows if r[1] == "12"]
        hit = next(r for r in arm if r[0] == "point" and r[-1])
        self.assertTrue(parse_arm(iter(arm), "12")["hit"])
        hit[-1] = None
        with self.assertRaises(ValueError):
            parse_arm(iter(arm), "12")
        arm = [r for r in rows if r[1] == "4"]
        arm[1][-1] = [arm[1][6], "1" * 64]
        with self.assertRaises(ValueError):
            parse_arm(iter(arm), "4")

    def test_checked_clock_intervals(self):
        from pathlib import Path

        from prefix_report import intervals, read_seed

        seed = p.SEEDS[0]
        runs = read_seed(Path(__file__).parent / "contexts" / "prefix", seed)["runs"]
        span = list(intervals(runs))
        self.assertTrue(span)
        self.assertEqual(
            span[-1][1], min(a["curve"][-1]["elapsed"] for a in runs.values())
        )
        for start, end, who, fixed, grow in span:
            self.assertLess(start, end)
            self.assertLessEqual(max(fixed["elapsed"], grow["elapsed"]), start)
            self.assertIn(who, p.FIXED)
            best = min(
                next(
                    x["bpb"]
                    for x in reversed(runs[k]["curve"])
                    if x["elapsed"] <= start
                )
                for k in p.FIXED
            )
            self.assertEqual(best, fixed["bpb"])
