import math
import unittest

from pretrained import fit, interpolate, lookup


class TokenOverlayTests(unittest.TestCase):
    def test_isolated_rows_and_longest_suffix(self):
        counts = fit([[8, 3, 7, 5], [8, 3, 7, 5], [9, 3, 7, 6]])
        self.assertEqual(lookup(counts, [8, 3, 7, 99], 3), {5: 2})
        self.assertEqual(lookup(counts, [1, 3, 7, 5], 3), {5: 2, 6: 1})
        self.assertEqual(lookup(counts, [5, 8, 3], 2), {})
        self.assertEqual(lookup(counts, [3, 7, 8], 1), {})

    def test_sparse_mixture_equals_dense(self):
        probs = [0.35, 0.3, 0.2, 0.15]
        counts = {1: 5, 3: 1}
        for mix in (0, 0.1, 0.8):
            dense = [
                (1 - mix * 6 / 14) * p + mix * counts.get(i, 0) / 14
                for i, p in enumerate(probs)
            ]
            for gold in range(4):
                sparse = {i: probs[i] for i in (0, gold, *counts)}
                loss, correct = interpolate(gold, 0, sparse, counts, mix)
                self.assertAlmostEqual(loss, -math.log2(dense[gold]))
                self.assertEqual(correct, int(gold == dense.index(max(dense))))
