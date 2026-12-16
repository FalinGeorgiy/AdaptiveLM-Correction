"""Numerical checks for fitting a standard network from three-byte statistics."""

import unittest
from itertools import pairwise, permutations
from unittest.mock import patch

import numpy as np

from context_design import METHODS, SEEDS, order, split
from context_init import CODES, PAIRS, codes, factor, indexes, initialize, transitions
from test_count_init import fixture


class ContextTests(unittest.TestCase):
    def test_orders_balance_position_and_neighbors(self):
        for part in ("a", "b"):
            rows = [order(s) for s in SEEDS if split(s) == part]
            for column in zip(*rows, strict=True):
                self.assertCountEqual(column, METHODS)
            self.assertCountEqual(
                [p for row in rows for p in pairwise(row)], permutations(METHODS, 2)
            )

    def test_context_boundaries(self):
        data = fixture()
        table = transitions(data)
        for a, b in zip(table, transitions(data[::-1]), strict=True):
            np.testing.assert_array_equal(a, b)
        ids, _, _, probs = table
        self.assertTrue((probs > 0).all())
        np.testing.assert_allclose(probs.sum(1), 1)
        idx = indexes(table, data)
        np.testing.assert_array_equal(idx[:, 0], ids[data[:, 0]])
        self.assertTrue((idx[:, 1] < CODES + PAIRS).all())
        self.assertGreaterEqual(idx.max(), CODES + PAIRS)
        for n in (1, 2, 3):
            np.testing.assert_array_equal(indexes(table, data[:, :n]), idx[:, :n])

    def test_code_separation_and_uniform_fit(self):
        bank = codes()
        np.testing.assert_allclose(np.linalg.norm(bank, axis=1), 1)
        self.assertLessEqual((bank @ bank.T - np.eye(CODES)).max(), 0.500001)
        h, w = factor(np.full((32, 256), 1 / 256))
        np.testing.assert_allclose(h @ w.T, 0)
        np.testing.assert_allclose(np.linalg.norm(h, axis=1), 1)

    def test_low_rank_fixture_matches_network_and_is_causal(self):
        import mlx.core as mx

        from count_train import DIRECT
        from model import LM

        rows = fixture()
        model = LM(DIRECT)
        initialize(model, rows)
        table = transitions(rows)
        probe = rows[:5, :-1].copy()

        def predict():
            return np.array(mx.softmax(model(mx.array(probe, mx.int32)), axis=-1))

        z = predict()
        np.testing.assert_allclose(z, table[-1][indexes(table, probe)], atol=0.001)
        probe[:, 17:] = 88
        np.testing.assert_allclose(z[:, :17], predict()[:, :17], atol=1e-5)

    def test_direct_skips_optimizer(self):
        from count_train import DIRECT, train_model
        from model import evaluate

        rows = np.random.default_rng(42).integers(0, 256, (33, 129), dtype=np.uint8)
        with patch("count_train.optim.AdamW", side_effect=AssertionError):
            model, stats = train_model(rows[:32], rows[32:], "direct", 42, DIRECT)
        self.assertEqual(stats["steps"], 0)
        self.assertEqual(stats["parameters"], 1268736)
        self.assertEqual(stats["epochs"][0]["valid"], evaluate(model, rows[32:]))
        self.assertGreater(stats["build_s"], 0)
        with self.assertRaises(ValueError):
            train_model(rows[:32], rows[:1], "direct", 42, DIRECT)
