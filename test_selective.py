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


class EncodingTests(unittest.TestCase):
    def test_roundtrip_ignores_only_padding(self):
        from code_lexicon import IGNORE, dictionary, digest, encode

        a = (b"!one two one three std::vector<T> ++\n" * 4)[:129]
        b = b"x" + b"\x00\xff" * 64
        vocab = dictionary([a, b], 259)
        self.assertEqual(digest(vocab), digest(dictionary([b, a], 259)))
        inverse = {v: k for k, v in vocab.items()}
        for raw in (a, b, bytes(range(129)), b"X" * 129, b"X" + b" " * 128):
            row = encode(raw, vocab)
            decoded = b"".join(
                inverse[t] if t >= 256 else bytes([t]) for t in row if t != IGNORE
            )
            self.assertEqual(len(row), 129)
            self.assertEqual(decoded, raw)
            self.assertEqual(row[0], raw[0])
            self.assertEqual(
                row.count(IGNORE), 0 if IGNORE not in row else 129 - row.index(IGNORE)
            )
        with self.assertRaises(ValueError):
            encode(b"x", vocab)

    def test_lexical_ties_are_stable(self):
        from code_lexicon import dictionary

        self.assertEqual(dictionary([b"!zz aa"], 258), {b"aa": 256, b"zz": 257})


class SelectiveDecisionTests(unittest.TestCase):
    def test_strongest_eligible_and_exact_two_points(self):
        from selective_report import best, eligible, win

        runs = {k: dict(total=40.0, accuracy=0.70) for k in p.ARMS}
        runs["4"].update(total=20.0, accuracy=0.67999)
        runs["5"].update(total=25.0, accuracy=0.68)
        runs["every8"].update(total=27.0, accuracy=0.681)
        self.assertTrue(eligible(runs, "every8"))
        self.assertFalse(eligible(runs, "4"))
        self.assertEqual(best(runs), "5")
        self.assertFalse(win(runs, "every8"))
        runs["every8"]["total"] = 25.0
        self.assertFalse(win(runs, "every8"))
        runs["every8"]["total"] = 24.0
        self.assertTrue(win(runs, "every8"))
        runs["every8"]["accuracy"] = 0.67999
        self.assertFalse(win(runs, "every8"))

    def test_layer_and_capture_checks(self):
        from selective_report import read_arm

        rows = [
            ["start", "every8", "a" * 64, 1.0],
            ["point", "every8", 128, 12, 2.0, 0.60, 1.8, 3.0],
            [
                "end",
                "every8",
                "b" * 64,
                4.0,
                5.0,
                1024,
                p.counts("every8", 128),
                [[4, False, 112, 1], [12, False, 16, 1]],
            ],
        ]
        self.assertEqual(read_arm(iter(rows), "every8", 128, 128)["total"], 5.0)
        rows[-1][-1][1][-1] = 0
        with self.assertRaises(ValueError):
            read_arm(iter(rows), "every8", 128, 128)
        rows[-1][-1][1][-1] = 1
        rows[-1][-2][8] += 1
        with self.assertRaises(ValueError):
            read_arm(iter(rows), "every8", 128, 128)

    def test_clock_comparison_on_overlap(self):
        from selective_report import equal_time

        def seq(*points):
            return dict(curve=[dict(elapsed=x, bpb=y) for x, y in points])

        runs = {
            "6": seq((1.0, 4.0), (2.0, 2.0), (5.0, 1.0)),
            "freeze": seq((1.5, 4.0), (3.0, 1.0), (4.0, 0.9)),
        }
        self.assertAlmostEqual(equal_time(runs, "freeze", "6"), 0.4)
        runs["freeze"] = seq((6.0, 3.0), (7.0, 2.0))
        self.assertIsNone(equal_time(runs, "freeze", "6"))


class CostBreakdownTests(unittest.TestCase):
    def test_components_and_active_parameters(self):
        from selective_cost import active, parameters, parts

        self.assertEqual(
            parts(dict(setup=1.0, fit=11.0, updates=8.0, total=14.0)),
            (1.0, 8.0, 2.0, 3.0),
        )
        with self.assertRaises(ValueError):
            parts(dict(setup=1.0, fit=7.0, updates=8.0, total=14.0))
        for size in p.SIZES:
            self.assertEqual(active(size, 12), parameters(size))
        self.assertEqual(active("tokens", 4), 106926336)
        self.assertEqual(active("small", 5), 618912)

    def test_paired_differences(self):
        from selective_cost import matched

        runs = [
            {
                "a": dict(total=t, bpb=1.5, accuracy=0.75),
                "b": dict(total=u, bpb=1.5, accuracy=0.75),
            }
            for t, u in [(1, 2), (4, 5), (21, 3)]
        ]
        self.assertEqual(matched("a", "b", runs), (-1.0, 0.0, 0.0, 2, 3))
