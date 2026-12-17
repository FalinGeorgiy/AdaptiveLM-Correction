"""Audit the new packed-token schedule without GPU dependencies."""

import unittest
from array import array

import tall_plan as t
from tall_data import N_TRAIN, encode_file, windows


class TallTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(N_TRAIN, t.BATCH * t.N)
        self.assertEqual(t.BATCH * t.N * 128, 100663296)
        for s in t.SEEDS:
            self.assertCountEqual(t.order(s), t.ARMS)
        for k in t.ARMS:
            times = []
            for a in range(0, t.N, t.PERIOD):
                for lo, hi, route in t.intervals(k, a, (0, 23)):
                    self.assertEqual(lo, len(times))
                    self.assertEqual(list(route), sorted(set(route)))
                    times.extend([len(route)] * (hi - lo))
            self.assertEqual(len(times), t.N)
            if k in t.FIXED:
                self.assertEqual(set(times), {int(k)})
            else:
                self.assertEqual(times.count(24), 896)
                self.assertEqual(times.count(2), 11392)
        self.assertEqual(t.N // t.SAVE, 8)

    def test_packed_rows_are_real(self):
        vocab = {b"source": 256, b"  ": 257}
        raw = (b"source  ()\t {x=42;}\n\xff" * 50) + b"!"
        data = encode_file(raw, vocab)
        ids = array("H")
        ids.frombytes(data)
        inverse = {v: k for k, v in vocab.items()}
        decoded = b"".join(inverse[k] if k >= 256 else bytes([k]) for k in ids)
        self.assertEqual(raw, decoded)
        pieces = list(windows(data))
        self.assertEqual(len(pieces), len(ids) // 129)
        self.assertTrue(all(len(row) == 258 for row in pieces))
        self.assertEqual(b"".join(pieces), data[: 258 * len(pieces)])


class DecisionTests(unittest.TestCase):
    def test_strict_and_full_comparisons(self):
        from tall_report import best, three, win

        runs = {
            "1": dict(accuracy=0.54, total=5.0),
            "2": dict(accuracy=0.55, total=7.0),
            "24": dict(accuracy=0.56, total=30.0),
            "grad": dict(accuracy=0.54, total=10.0),
        }
        self.assertTrue(three(runs))
        self.assertEqual(best(runs), "1")
        self.assertFalse(win(runs))
        runs["grad"]["total"] = 10.001
        self.assertFalse(three(runs))
        runs["grad"]["total"] = 4.0
        runs["grad"]["accuracy"] = 0.5399
        self.assertFalse(three(runs))
        self.assertFalse(win(runs))
        runs["grad"]["accuracy"] = 0.54
        self.assertTrue(win(runs))

    def test_routes_and_saves(self):
        from tall_report import parameters, parse_arm

        self.assertEqual(parameters("grad"), 32223360)
        rows = [["start", "grad", "f" * 64, 32223360, 0.5]]
        for j in range(1, 49):
            step = j * 256
            score = [0.01] * 24
            score[-1] = 0.9
            ck = str(j // 6) * 64 if j % 6 == 0 else None
            rows.append(
                [
                    "point",
                    "grad",
                    step,
                    1.65,
                    0.55,
                    j,
                    2 * j,
                    2 * j + 0.1,
                    ck,
                    [0, 23],
                    score,
                ]
            )
        rows.append(
            [
                "end",
                "grad",
                [t.N] + [896] * 22 + [t.N],
                [[list(range(24)), 896, 1], [[0, 23], 11392, 1]],
                1,
                97.0,
            ]
        )

        def check():
            return parse_arm(iter(rows), "grad", "f" * 64)

        self.assertEqual(check()["target"], 12.1)
        rows[6][8] = None
        with self.assertRaises(ValueError):
            check()
        rows[6][8] = "1" * 64
        rows[10][9] = [0, 1]
        with self.assertRaises(ValueError):
            check()

    def test_one_fixed_control_across_seeds(self):
        from tall_efficiency import common, dominant_fixed

        runs = []
        for lead in ("4", "6", "4"):
            row = {k: dict(total=float(k), accuracy=0.61, bpb=2.0) for k in t.FIXED}
            row["3"].update(accuracy=0.68, bpb=1.5)
            row[lead].update(accuracy=0.70, bpb=1.4)
            row["grad"] = dict(total=3.1, accuracy=0.67, bpb=1.51)
            runs.append(row)
        self.assertIsNone(common(runs, 0.01))
        self.assertEqual(common(runs, 0.02), "3")
        self.assertEqual(dominant_fixed(runs, "grad"), ["3"])
        runs[0]["grad"]["total"] = 3.0
        self.assertEqual(dominant_fixed(runs, "grad"), [])

    def test_depth_crossovers_use_only_observable_checkpoints(self):
        from tall_depth import comparisons

        def curve(seconds, values):
            return dict(
                curve=[
                    dict(elapsed=(i + 1) * seconds, sha=i + 1, accuracy=v, bpb=2 - v)
                    for i, v in enumerate(values)
                ]
            )

        pairs = [
            {
                "4": curve(2, [0.5, 0.65, 0.5, 0.65, 0.65, 0.65, 0.65, 0.65]),
                "2": curve(1, [0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.7]),
            }
            for _ in range(3)
        ]
        counts, first, through, clock = comparisons(pairs, "4", "2")
        self.assertEqual(counts, [0, 3, 0, 3, 3, 3, 3, 0])
        self.assertEqual(first, 2)
        self.assertIsNone(through)
        self.assertEqual(clock, [False] * 3)
        for r in pairs:
            r["2"]["curve"][-1].update(accuracy=0.6, bpb=1.4)
        self.assertEqual(comparisons(pairs, "4", "2")[2:], (4, [True] * 3))
        pairs[0]["4"]["curve"][-1]["sha"] = None
        with self.assertRaises(ValueError):
            comparisons(pairs, "4", "2")

    def test_work_and_last_period(self):
        from tall_efficiency import routes, work

        a = [12288, 12288] + [896] * 22
        b = [12288, 12288 - 112, 896 + 112] + [896] * 21
        self.assertEqual(work(a), work(b))
        self.assertLess(work(a)[0], work(a)[1])
        self.assertGreater(work(a)[0], work([12288] * 3)[0])
        self.assertLess(work(a)[0], work([12288] * 4)[0])
        run = dict(counts=b, curve=[dict(route=[0, 1])] * 47 + [dict(route=[0, 2])])
        self.assertEqual(routes(run), (2, 47, 11280, 1, 2))

    def test_change_diagnostic(self):
        from tall_efficiency import transitions

        def point(i, a, j):
            return dict(
                step=i, accuracy=a, bpb=2 - a, route=[0, j], scores=[0, 0.2, 0.3]
            )

        runs = {
            "grad": dict(curve=[point(1, 0.7, 1), point(2, 0.66, 2), point(3, 0.4, 1)]),
            "prefix": dict(
                curve=[point(1, 0.71, 1), point(2, 0.72, 1), point(3, 0.73, 1)]
            ),
        }
        (event,) = transitions(runs)
        self.assertTrue(event[0])
        self.assertAlmostEqual(event[1], -4)
        self.assertAlmostEqual(event[2], -5)
        self.assertAlmostEqual(event[3], 0.04)
        self.assertEqual(event[4:7], (2, 2, 3))
        self.assertAlmostEqual(event[7], 0.1)

    def test_six_points_change_the_competition_too(self):
        from tall_tolerance import compare

        r = {
            "2": dict(total=62, accuracy=0.69),
            "6": dict(total=118, accuracy=0.72),
            "24": dict(total=457, accuracy=0.74),
            "grad": dict(total=109, accuracy=0.68),
        }
        original = compare(r, "grad", 0.02)
        wider = compare(r, "grad", 0.06)
        self.assertEqual(original["fast"], "6")
        self.assertFalse(original["eligible"])
        self.assertTrue(wider["three"])
        self.assertEqual(wider["fast"], "2")
        self.assertFalse(wider["strict"])
        r["grad"]["accuracy"] = 0.67999
        self.assertFalse(compare(r, "grad", 0.06)["three"])
