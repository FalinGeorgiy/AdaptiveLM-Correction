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
