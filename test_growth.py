"""Numerical and data-isolation tests for the progressive training experiment."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from count_train import CONTEXT, WIDE
from generalization import independent
from grow import blocks, expand
from growth_design import MAX_RATE, MIN_RATE, ORDERS, split
from growth_train import estimate_rate, fit
from model import LM


class GrowthTests(unittest.TestCase):
    def test_expansion_preserves_logits_including_nondefault_norms(self):
        mx.random.seed(789)
        small = LM(replace(CONTEXT, width=16, layers=2, split=1))
        large = LM(replace(CONTEXT, width=48, layers=4, split=3))
        for layer in [
            small.tail.ln,
            *[n for b in blocks(small) for n in (b.ln1, b.ln2)],
        ]:
            layer.weight = mx.random.uniform(low=0.5, high=1.5, shape=(16,))
            layer.bias = mx.random.uniform(low=-0.2, high=0.2, shape=(16,))
        x = mx.array([[11, 4, 10, 2, 94, 0, 66], [2, 0, 1, 1, 2, 2, 1]])
        expand(small, large)
        np.testing.assert_allclose(np.array(small(x)), np.array(large(x)), atol=2e-5)
        with self.assertRaises(ValueError):
            expand(large, small)

    def test_probe_is_bounded_and_monotone(self):
        self.assertEqual(estimate_rate(0), MAX_RATE)
        self.assertEqual(estimate_rate(1e8), MIN_RATE)
        self.assertAlmostEqual(estimate_rate(4e-4) * 2, estimate_rate(1e-4))
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(FloatingPointError):
                estimate_rate(bad)

    def test_probe_does_not_fit_validation_rows(self):
        cfg = replace(WIDE, width=256, layers=7, split=4, batch=4)
        rows = np.random.default_rng(38).integers(0, 8, (10, 129), dtype=np.uint8)

        def run(valid):
            # Compare exact hashes on a single CPU stream. Parallel GPU
            # reductions can differ in their final bits across identical fits.
            with mx.stream(mx.cpu):
                return fit(rows[:8], valid, "grow-auto", 789, cfg)[1]

        a, b = run(rows[8:9]), run(rows[9:])
        self.assertEqual(a["final"], b["final"])
        self.assertEqual([x["step"] for x in a["calibration"]], [1, 2])
        self.assertLess(a["max_logit_gap"], 0.005)
        self.assertGreater(a["min_new_output_max"], 0)
        with self.assertRaises(ValueError):
            run(rows[:1])

    def test_source_guard_and_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "zlib-1.3.1.tar.gz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                independent(root, {})
        for part in "abc":
            a, b = [order for s, order in ORDERS.items() if split(int(s)) == part]
            self.assertEqual(a, b[::-1])
