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
