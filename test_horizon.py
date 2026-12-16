"""Numerical, isolation and protocol tests for the longer training schedules."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from count_train import WIDE
from growth_train import switch
from horizon_bench import fit
from horizon_design import SCREEN, choose, orders
from model import LM
from suffix_init import BUDGET, MID, estimate, indices, initialize
from test_count_init import fixture


def schedule_probe(*args, **kwargs):
    """Exercise all optimizer steps cheaply on CPU.

    Test the actual 256-wide initializer and its attention lags separately.
    These tests isolate the schedule with a seeded, randomly initialized
    compact LM. Growth, evaluation, differentiation and updates stay real.
    """
    small = replace(MID, width=32, layers=2, split=1, batch=4)
    large = replace(WIDE, width=96, layers=3, split=2, batch=4)

    def random_start(model, rows, *, extended):
        # The LM constructor has already populated the weights.
        return None

    # Compare fingerprints on one CPU stream to avoid parallel reduction noise.
    with (
        mx.stream(mx.cpu),
        patch("horizon_bench.MID", small),
        patch("horizon_bench.LONG", small),
        patch("horizon_bench.suffix_init.initialize", random_start),
    ):
        return fit(*args, **kwargs, wide=large)


class HorizonTests(unittest.TestCase):
    def test_strictly_positive_gain_and_boundaries(self):
        rows = np.array([[3] * 129, [4] * 129], np.uint8)
        ids, tables, par, probs = estimate(rows)
        self.assertTrue((probs > 0).all())
        np.testing.assert_allclose(probs.sum(1), 1)
        self.assertTrue(all(len(x) <= k for x, k in zip(tables, BUDGET)))
        self.assertTrue((par < np.arange(len(par))).all())
        idx = indices(ids, tables, rows)
        for t in (1, 2, 3, 4, 8):
            np.testing.assert_array_equal(idx[:, :t], indices(ids, tables, rows[:, :t]))
        np.testing.assert_array_equal(idx[:, 0], ids[rows[:, 0]])
        for t, keys in enumerate(tables[1:], 2):
            self.assertTrue(
                set(keys)
                <= {int(ids[i]) * sum(88**j for j in range(t)) for i in (3, 4)}
            )
        self.assertRaises(ValueError, estimate, rows[:, :128])

    def test_suffix_matches_network(self):
        rows = fixture()
        ids, tables, parents, probs = estimate(rows)
        self.assertEqual(len(tables), 4)
        ids2, tables2, parents2, probs2 = estimate(rows[::-1])
        for a, b in zip(
            [ids, parents, probs, *tables],
            [ids2, parents2, probs2, *tables2],
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)
        m = LM(MID)
        initialize(m, rows)
        x = rows[:2, :32].copy()
        idx = indices(ids, tables, x)
        expected = probs[idx]
        actual = np.array(mx.softmax(m(mx.array(x, mx.int32)), axis=-1))
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=0)
        target = LM(
            replace(
                WIDE,
                width=512,
                layers=len(m.prefix.layers) + len(m.tail.layers) + 1,
                split=4,
            )
        )
        self.assertLess(switch(m, target, mx.array(x[:1, :10], mx.int32)), 0.005)
        x[:, 7:] = 4
        altered = np.array(mx.softmax(m(mx.array(x, mx.int32)), axis=-1))
        np.testing.assert_allclose(actual[:, :7], altered[:, :7], atol=1e-6)

    def test_screen_never_selects_on_test(self):
        screen = {
            k: dict(curve=[dict(bpb=3.0)] * 3, elapsed_s=i + 1)
            for i, k in enumerate(SCREEN)
        }
        self.assertEqual(choose(screen), "late")
        screen["middle"]["curve"][0] = {"bpb": 2.9}
        self.assertEqual(choose(screen), "middle")
        seq = list(orders("middle").values())
        self.assertEqual([x[0] for x in seq], ["wide", "middle", "middle", "wide"])
        screen["late"]["test"] = {}
        with self.assertRaises(ValueError):
            choose(screen)

    def test_two_stage_restarts_and_batch_pairing(self):
        rows = fixture()

        def trial(mode, valid):
            return schedule_probe(rows[:12], valid, mode, 28, steps=4, every=2)[1]

        a = trial("wide", rows[12:14])
        b = trial("middle", rows[12:14])
        c = trial("middle", rows[14:16])
        for key in ("order", "prior_hash", "wide_hash"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(b["final"], c["final"])
        self.assertEqual([e["wide"] for e in b["curve"]], [False, False, True])
        self.assertEqual([v["step"] for v in b["calibration"]], [1, 3])
        self.assertLess(b["max_logit_gap"], 0.005)
        with self.assertRaises(ValueError):
            trial("middle", rows[10:12])


class ExtendedTests(unittest.TestCase):
    def test_long_contexts_and_short_prefixes(self):
        from suffix_init import LONG

        rows = np.tile(fixture(), (4, 1))
        ids, tables, _, probs = estimate(rows, extended=True)
        self.assertEqual(len(tables), 8)
        m = LM(LONG)
        initialize(m, rows, extended=True)
        x = rows[:2, :32].copy()
        idx = indices(ids, tables, x)
        actual = np.array(mx.softmax(m(mx.array(x, mx.int32)), axis=-1))
        np.testing.assert_allclose(actual, probs[idx], atol=2e-4, rtol=0)
        target = LM(
            replace(
                WIDE,
                width=512,
                layers=len(m.prefix.layers) + len(m.tail.layers) + 1,
                split=4,
            )
        )
        self.assertLess(switch(m, target, mx.array(x[:1, :10], mx.int32)), 0.005)
        x[:, 7:] = 4
        altered = np.array(mx.softmax(m(mx.array(x, mx.int32)), axis=-1))
        np.testing.assert_allclose(actual[:, :7], altered[:, :7], atol=1e-6)

    def test_extended_transfer_and_final_readout(self):
        from model import evaluate

        rows = fixture()

        def run(every):
            return schedule_probe(
                rows[:12],
                rows[12:14],
                "late",
                991,
                steps=3,
                every=every,
                extended=True,
            )

        m, b = run(1)
        self.assertLess(b["max_logit_gap"], 0.005)
        self.assertEqual([x["step"] for x in b["calibration"]], [3])
        self.assertEqual(b["final"], run(3)[1]["final"])
        with mx.stream(mx.cpu):
            self.assertEqual(b["curve"][-1]["bpb"], evaluate(m, rows[12:14])["bpb"])

    def test_scaled_wide_control_has_identical_training_path(self):
        rows = fixture()

        def trial(scale):
            return schedule_probe(
                rows[:12],
                rows[12:14],
                "wide",
                73,
                steps=2,
                every=1,
                scale_only=scale,
            )

        a, ra = trial(False)
        b, rb = trial(True)
        self.assertEqual(ra["train_nll"], rb["train_nll"])
        self.assertEqual(ra["prior_hash"], rb["prior_hash"])
        x = mx.array(rows[13:15, :-1], mx.int32)
        np.testing.assert_allclose(
            np.array(a(x) * 0.8), np.array(b(x)), atol=5e-5, rtol=0
        )
