"""Small capacity-screen acceptance tests. No network, framework or training."""

import json
import math
import unittest

import small_plan as p
from small_report import HASHES, audit, by_time, describe, persistent


def fixture():
    rows = [
        dict(
            kind="config",
            seed=p.SEED,
            steps=p.STEPS,
            batch=p.BATCH,
            width=p.WIDTH,
            depth=p.DEPTH,
            gpu="fixture",
            torch="mock",
            cuda="mock",
            numpy="mock",
        ),
        dict(kind="data", hashes=HASHES, setup=1),
    ]
    for arm, depth in zip(p.ARMS, (p.SHORT, p.DEPTH), strict=True):
        rows.append(dict(kind="start", arm=arm, initial="a" * 64, parameters=1399104))
        for i in range(p.CHECK, p.STEPS + 1, p.CHECK):
            rows.append(
                dict(
                    kind="point",
                    arm=arm,
                    step=i,
                    depth=depth,
                    bpb=1.6,
                    accuracy=0.68,
                    train=2,
                    elapsed=i,
                )
            )
        rows.append(
            dict(
                kind="end",
                arm=arm,
                final="b" * 64,
                peak=123,
                reserved=456,
                hit=None,
                total=p.STEPS + 2,
            )
        )
    return rows


def encode(rows):
    return "".join("SMALL " + json.dumps(row) + "\n" for row in rows) + "SMALL_OK\n"


class SmallTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(p.STEPS * p.BATCH * 128, 50331648)
        self.assertAlmostEqual(p.rate(p.WARM), p.PEAK)
        self.assertAlmostEqual(p.rate(p.STEPS), 0.1 * p.PEAK)
        with self.assertRaises(ValueError):
            p.rate(0)

    def test_joint_target_and_verified_checkpoint(self):
        rows = fixture()
        self.assertIn("miss", describe(*audit(encode(rows))))
        rows[-2].update(accuracy=p.ACCURACY, bpb=p.TARGET)
        with self.assertRaises(ValueError):
            audit(encode(rows))
        rows[-2].update(ready=p.STEPS + 1, checkpoint="c" * 64)
        rows[-1]["hit"] = p.STEPS
        self.assertEqual(audit(encode(rows))[2][-1]["hit"]["ready"], p.STEPS + 1)
        rows[-2].update(bpb=p.TARGET + 0.001)
        with self.assertRaises(ValueError):
            audit(encode(rows))

    def test_reject_incomplete_or_unpaired_logs(self):
        for i, changes in (
            (2, dict(initial="c" * 64)),
            (3, dict(depth=p.DEPTH)),
            (-2, dict(train=math.nan)),
            (-3, dict(elapsed=1)),
            (1, dict(hashes={})),
            (-1, dict(hit=512)),
        ):
            rows = fixture()
            rows[i].update(changes)
            with self.assertRaises(ValueError):
                audit(encode(rows))
        with self.assertRaises(ValueError):
            audit(encode(fixture()[:-1]))
        with self.assertRaises(ValueError):
            audit(encode(fixture()).removesuffix("SMALL_OK\n"))

    def test_no_future_or_extrapolated_scores(self):
        small = [dict(elapsed=t) for t in (2, 4, 6)]
        full = [dict(elapsed=t) for t in (1, 3, 6, 7)]
        self.assertEqual(
            list(by_time(small, full)), [(small[0], full[1]), (small[2], full[2])]
        )

    def test_lead_must_persist(self):
        a, b = dict(bpb=2, accuracy=0.7), dict(bpb=1.99, accuracy=0.7, step=5)
        self.assertIsNone(persistent([(a, b)] * 2))
        self.assertEqual(persistent([(a, b)] * 3), 5)
        self.assertIsNone(persistent([(a, b)] * 3 + [(a, dict(b, accuracy=0.69))]))


class BudgetTests(unittest.TestCase):
    def test_feasibility_bound(self):
        from small_budget import fraction

        self.assertAlmostEqual(fraction(1 / 3), 0.75)
        self.assertAlmostEqual(fraction(1 / 3, overhead=0.05), 0.825)
        self.assertGreater(fraction(0.51), 1)
        self.assertEqual(fraction(0.5), 1)
        self.assertEqual(fraction(1), math.inf)
        self.assertEqual(fraction(1.1, steps_ratio=0.45), 0)
        with self.assertRaises(ValueError):
            fraction(float("nan"))

    def test_no_checkpoint_in_typical_rate(self):
        from small_budget import typical_step

        self.assertEqual(
            typical_step([dict(elapsed=1, ready=3, step=8), dict(elapsed=5, step=16)]),
            0.25,
        )

    def test_old_pilot_time_grid(self):
        from pathlib import Path

        folder = Path(__file__).parent / "contexts" / "capacity-pilot" / "runs"
        short, full = (
            [
                dict(r, elapsed=r["elapsed_s"])
                for r in json.loads((folder / f"86417-{depth}.json").read_bytes())[
                    "curve"
                ]
            ]
            for depth in (4, 8)
        )
        points = list(by_time(short, full))
        self.assertEqual(len(points), 13)
        self.assertTrue(
            all(
                a["bpb"] < b["bpb"] and a["accuracy"] > b["accuracy"] for a, b in points
            )
        )
        self.assertEqual(persistent(list(zip(short, full, strict=True))), 2560)


class SwitchTests(unittest.TestCase):
    def test_controller_cannot_read_future_checks(self):
        from small_switch import decide

        self.assertFalse(decide("auto", 2048, [2.0] * 8))
        self.assertTrue(decide("auto", 2304, [2.0] * 9))
        self.assertFalse(decide("auto", 2304, [2.0] * 8 + [1.8]))
        self.assertFalse(decide("auto", 2304, [2.0] * 7 + [1.8, 2.0]))
        self.assertFalse(decide("auto", p.STEPS, [2.0] * (p.STEPS // p.CHECK)))
        with self.assertRaises(ValueError):
            decide("auto", 2304, [2.0] * 10)
        with self.assertRaises(ValueError):
            decide("auto", 2304, [2.0] * 8 + [float("nan")])

    def test_fixed_rule(self):
        from small_switch import decide

        self.assertEqual(
            [i for i in range(p.CHECK, p.STEPS + 1, p.CHECK) if decide("late", i, [])],
            [5376],
        )
