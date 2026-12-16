"""Numerical checks for the sampler, including the raw language-model gradient."""

import unittest

import numpy as np

from sampler import features, partition, sample_indices


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).integers(256, size=(32, 17), dtype=np.uint8)

    def test_feature_counts_and_target_exclusion(self):
        row = np.array([[1, 2, 2, 4]], dtype=np.uint8)
        f = features(row)[0]
        self.assertEqual(
            (f[1], f[2], f[256 + 133], f[256 + 8], f.sum()), (1, 2, 1, 1, 5)
        )
        other = self.x.copy()
        other[:, -1] ^= 255
        np.testing.assert_array_equal(features(self.x), features(other))
        for c in (1, 16):
            indices = sample_indices(self.x, np.random.default_rng(8), c)
            self.assertEqual(len(indices), 24)
            self.assertTrue((np.diff(indices) > 0).all())
            np.testing.assert_array_equal(
                indices, sample_indices(other, np.random.default_rng(8), c)
            )

    def test_score_matches_direct_minimum(self):
        rng = np.random.default_rng(12)
        groups = rng.permuted(np.broadcast_to(np.arange(32), (16, 32)), axis=1).reshape(
            16, 4, 8
        )
        f = features(self.x)
        losses = ((f[groups].mean(axis=2) - f.mean(axis=0)) ** 2).sum(axis=(1, 2))
        picked = partition(self.x, np.random.default_rng(12))
        np.testing.assert_array_equal(picked, groups[losses.argmin()])
        for c in (1, 16):
            p = partition(self.x, np.random.default_rng(0), c)
            np.testing.assert_array_equal(np.sort(p.ravel()), np.arange(32))
            np.testing.assert_array_equal(
                np.bincount(
                    np.concatenate([np.delete(p, i, axis=0).ravel() for i in range(4)])
                ),
                np.full(32, 3),
            )

    def test_invalid_inputs(self):
        for rows, c in [
            (self.x[:0], 1),
            (self.x[:7], 1),
            (self.x, 0),
            (self.x.astype(float), 1),
            (self.x[:, :2], 16),
        ]:
            with self.assertRaises(ValueError):
                sample_indices(rows, np.random.default_rng(0), c)

    def test_average_of_four_raw_gradients_is_full_gradient(self):
        import mlx.core as mx
        import mlx.nn as nn

        from correction import vec
        from model import LM, Config, objective

        mx.random.seed(2)
        m = LM(Config(width=16, layers=3, split=2, context=16, batch=8))
        rows = self.x[:8]
        groups = partition(rows, np.random.default_rng(4))

        def gradient(batch):
            b = mx.array(batch, mx.int32)
            _, g = nn.value_and_grad(m, lambda: objective(m, b, None, len(b)))()
            return np.array(vec(g))

        full = gradient(rows)
        parts = [gradient(np.delete(rows, g, axis=0)) for g in groups]
        err = np.linalg.norm(np.mean(parts, axis=0) - full) / np.linalg.norm(full)
        self.assertLess(err, 2e-5)


if __name__ == "__main__":
    unittest.main()
