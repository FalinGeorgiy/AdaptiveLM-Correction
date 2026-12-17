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


class FixedDepthTests(unittest.TestCase):
    def test_middle_arms_must_match(self):
        rows = fixture()
        for row in rows:
            if row.get("arm"):
                row["arm"] = {"four": "eight", "full": "six"}[row["arm"]]
                if row["kind"] == "point":
                    row["depth"] = p.DEPTHS[row["arm"]]
        audit(encode(rows), p.MIDDLE)
        with self.assertRaises(ValueError):
            audit(encode(rows))

    def test_budget_selection_uses_only_completed_points(self):
        from small_frontier import common, step_flops

        self.assertTrue(all(step_flops(d) < step_flops(d + 1) for d in (4, 6, 8)))

        def curve(times, losses):
            return dict(
                curve=[
                    dict(elapsed=t, bpb=b, accuracy=0.5)
                    for t, b in zip(times, losses, strict=True)
                ]
            )

        grid = list(
            common(
                {
                    4: curve([1, 3, 6], [3.0, 1.9, 1.8]),
                    6: curve([2, 4, 8], [2.5, 2.0, 1.0]),
                },
                "elapsed",
            )
        )
        self.assertEqual([(t, d) for t, d, _ in grid], [(2, 6), (3, 4), (4, 4), (6, 4)])


class GrowthTests(unittest.TestCase):
    def test_schedule_and_optimizer_age(self):
        for arm in (*p.ARMS, *p.MIDDLE, *p.GROWTH):
            sequence = [p.active(arm, i) for i in range(1, p.STEPS + 1)]
            for block in range(p.DEPTH):
                self.assertEqual(p.count(arm, block), sum(d > block for d in sequence))
        self.assertEqual(
            [p.active("staged", i) for i in (2048, 2049, 3072, 3073, 4096, 4097)],
            [4, 6, 6, 8, 8, 12],
        )
        self.assertEqual([p.active("late", i) for i in (5376, 5377)], [4, 12])


class ForkTests(unittest.TestCase):
    def test_decision_recomputed_from_immutable_log(self):
        from pathlib import Path

        from small_fork_report import audit_forks
        from small_frontier import load

        root = Path(__file__).parent / "contexts" / "small"
        initial = load(root)[4]["initial"]
        text = (root / "forks.log").read_text()
        forks, _ = audit_forks(text, initial)
        self.assertEqual(len(forks), 3)
        lines = text.splitlines()
        for attr, value in (
            ("choices", {"64": True, "512": True}),
            ("retained", 1),
            ("executed", 2),
        ):
            row = json.loads(lines[1][6:])
            row[attr] = value
            bad = [lines[0], "SMALL " + json.dumps(row), *lines[2:]]
            with self.assertRaises(ValueError):
                audit_forks("\n".join(bad), initial)


class TargetChecks(unittest.TestCase):
    def test_partial_depth_cannot_qualify_for_a_growth_target(self):
        rows = fixture()
        for row in rows:
            if "arm" not in row:
                continue
            row["arm"] = {"four": "staged", "full": "late"}[row["arm"]]
            if row["kind"] == "point":
                row["depth"] = p.active(row["arm"], row["step"])
        rows[3]["accuracy"] = 0.9
        _, _, runs = audit(encode(rows), p.GROWTH)
        self.assertIsNone(runs[0]["hit"])
        rows[3].update(ready=257, checkpoint="c" * 64)
        with self.assertRaises(ValueError):
            audit(encode(rows), p.GROWTH)

    def test_earned_target_does_not_imply_endpoint_parity(self):
        import copy
        from pathlib import Path

        from small_frontier import load
        from small_horizon_report import compare

        fixed = load(Path(__file__).parent / "contexts" / "small")
        candidate = copy.deepcopy(fixed[12])
        candidate["curve"][-1]["accuracy"] -= 0.01
        doc = compare(fixed, {"staged": candidate})
        self.assertIn("1.000×", doc)
        self.assertIn("Staged missed endpoint parity", doc)


class LocalRateTests(unittest.TestCase):
    def test_existing_schedule_unchanged(self):
        for i in range(1, p.STEPS + 1):
            self.assertEqual(p.rate(i), p.local_rate(i, 0))
            self.assertEqual(p.active("renew", i), p.active("staged", i))

    def test_only_new_groups_warm_up(self):
        for name in p.LOCAL:
            for start, depth in p.SCHEDULES[name][1:]:
                self.assertEqual(p.count(name, depth - 1), p.STEPS - start)
                self.assertEqual(p.local_rate(start, start), 0)
                self.assertEqual(p.local_rate(start + 1, start), p.PEAK / p.WARM)
                self.assertEqual(p.local_rate(start + p.WARM, start), p.PEAK)
                self.assertAlmostEqual(p.local_rate(p.STEPS, start), p.PEAK * 0.1)
        self.assertEqual(p.active("early", 512), 4)
        self.assertEqual(p.active("early", 513), 12)


class BackendChecks(unittest.TestCase):
    def test_graph_requires_full_depth_at_every_point(self):
        rows = fixture()
        for row in rows:
            if "arm" not in row:
                continue
            row["arm"] = {"four": "graph", "full": "eager"}[row["arm"]]
            if row["kind"] == "point":
                row["depth"] = p.DEPTH
        audit(encode(rows), p.BACKENDS)
        rows[3]["depth"] = 4
        with self.assertRaises(ValueError):
            audit(encode(rows), p.BACKENDS)

    def test_equal_metrics_do_not_establish_equal_weights(self):
        from copy import deepcopy
        from pathlib import Path

        from small_compare import evidence, ratio
        from small_frontier import load

        controls = load(Path(__file__).parent / "contexts" / "small")
        full = controls[12]
        other = deepcopy(full)
        other["end"]["final"] = "d" * 64
        other["hit"]["checkpoint"] = "c" * 64
        stats = evidence(full, other)
        self.assertFalse(stats["final"])
        self.assertFalse(stats["target"])
        self.assertEqual(stats["bpb"], 24)
        self.assertEqual(ratio(full, controls[4]), "—")
        self.assertEqual(ratio(controls[4], full), "—")


class RecordedExecutionTests(unittest.TestCase):
    def test_graph_and_eager_run_match_without_achieving_target(self):
        from pathlib import Path

        from small_compare import evidence, matched, ratio

        root = Path(__file__).parent / "contexts" / "small"
        fixed, _, runs, _ = matched(root, True)
        graph, eager = runs["graph"], runs["eager"]
        self.assertEqual(
            evidence(graph, eager),
            dict(initial=True, train=24, bpb=24, accuracy=24, target=None, final=True),
        )
        self.assertEqual(ratio(eager, graph), "—")
        self.assertNotEqual(graph["end"]["final"], fixed[12]["end"]["final"])
        self.assertIsNotNone(fixed[12]["hit"])
        self.assertTrue(all(not r["hit"] for r in runs.values()))
