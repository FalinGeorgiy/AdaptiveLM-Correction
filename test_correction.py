"""Small numerical checks on synthetic examples. No network or corpus dependency."""

import unittest
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from analyze import block_tokens, first_hit
from correction import audit, corrected, make_step, pool, projection, sketch, vec
from model import LM, Config, gate, objective
from train import fit

C = Config(
    width=16,
    layers=3,
    split=2,
    context=12,
    batch=8,
    warm=1,
    epochs=4,
    weight_limit=10.0,
    activation_limit=10.0,
)


class LinearTests(unittest.TestCase):
    def test_smoothing_matches_numpy(self):
        v = np.arange(24, dtype=np.float32).reshape(2, 4, 3) / 4
        x = np.array([[0, 1, 1, 2], [2, 2, 2, 3]], np.int32)
        ids = np.array([[0, 1, 2, 3, 200]], np.int32)
        actual = pool(mx.array(v), mx.array(x), mx.array(ids))
        expected = [
            (v[x == j].sum(0) + 4 * v.mean((0, 1))) / ((x == j).sum() + 4)
            for j in ids.ravel()
        ]
        np.testing.assert_allclose(np.array(actual)[0], expected, atol=1e-6)

    def test_pool_adjoint(self):
        x = np.array([[4, 4, 3, 8]], dtype=np.int32)
        ids = np.array([[8, 4, 5]], dtype=np.int32)
        w = np.array([[1.0, 2.0, 5.0]], dtype=np.float32)
        v = mx.arange(4, dtype=mx.float32).reshape(1, 4, 1)
        g = mx.grad(
            lambda t: mx.sum(pool(t, mx.array(x), mx.array(ids))[:, :, 0] * mx.array(w))
        )(v)
        expected = sum(
            vv * ((x == i).astype(float) + 4 / x.size) / ((x == i).sum() + 4)
            for i, vv in zip(ids[0], w[0], strict=True)
        )
        np.testing.assert_allclose(np.array(g)[..., 0], expected, atol=1e-6)

    def test_weight_alignment_and_zero_drift(self):
        now = mx.array([2.0, -3.0])
        history = now - mx.array([[1.0, 0.0], [0.5, 1.0], [-1.0, 0.0], [5.0, 0.0]])
        np.testing.assert_allclose(
            np.array(projection(now, history, 1)), [0.5, 0.0, 1.5]
        )
        np.testing.assert_allclose(
            np.array(projection(now, mx.stack([now] * 4), 2)), 0.0
        )
        np.testing.assert_allclose(
            np.array(
                projection(
                    now,
                    now - mx.array([[0.5, 0.0], [1.5, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                    2,
                )
            ),
            [1.0, 0.0],
        )

    def test_count_active_blocks(self):
        conf = dict(layers=6, split=4, batch=32, context=128)
        epochs = [{"fresh_fraction": f} for f in (1, 0.5, 0.25)]
        self.assertEqual(block_tokens(epochs, conf, 8), (6 + 4 + 3) * 32768)
        self.assertEqual(block_tokens([], conf, 8), 0)

    def test_no_false_target_hit(self):
        r = dict(
            epochs=[
                dict(elapsed_s=2, valid=dict(bpb=3.0)),
                dict(elapsed_s=3, valid=dict(bpb=2.9)),
            ]
        )
        self.assertIsNone(first_hit(r, 2.8))
        self.assertEqual(first_hit(r, 2.9), 3)


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(11)
        self.m = LM(C)
        self.x = np.random.default_rng(42).integers(
            0, 12, size=(24, 13), dtype=np.uint8
        )
        self.b = mx.array(self.x[:8], mx.int32)
        self.old = self.m.prefix(self.b[:, :-1])
        self.history = mx.stack([sketch(self.m)] * 4)
        self.noisy = self.old + mx.random.normal(self.old.shape) * 0.35
        self.delta = self.history - 0.01

    def grads(self, k, n=2):
        return nn.value_and_grad(
            self.m, lambda: corrected(self.m, self.b, self.noisy, self.delta, n, k)[0]
        )()

    def test_forward_and_backward_are_separate(self):
        for n in (2, 4):
            a, x = nn.value_and_grad(
                self.m, lambda: objective(self.m, self.b, self.noisy[n:], n)
            )()
            b, y = self.grads("transport", n)
            c, z = self.grads("project", n)
            d, w = self.grads("combined", n)
            self.assertAlmostEqual(a.item(), b.item(), places=5)
            self.assertAlmostEqual(c.item(), d.item(), places=5)
            for u, v in [(x, y), (z, w)]:
                np.testing.assert_allclose(
                    np.array(vec(u["tail"])), np.array(vec(v["tail"])), atol=1e-6
                )
                self.assertGreater(
                    mx.linalg.norm(vec(u["prefix"]) - vec(v["prefix"])).item(), 1e-5
                )
            np.testing.assert_allclose(
                np.array(vec(x["prefix"])), np.array(vec(z["prefix"])), atol=1e-6
            )

    def test_zero_displacement_and_exact_cache(self):
        base = objective(self.m, self.b, None, 8)
        for k in ("combined", "unscaled", "project"):
            value, _, _ = corrected(self.m, self.b, self.old, self.history, 2, k)
            self.assertAlmostEqual(base.item(), value.item(), places=5)
        val, _, _ = corrected(self.m, self.b, self.noisy, self.history, 2, "combined")
        self.assertAlmostEqual(
            val.item(), objective(self.m, self.b, self.noisy[2:], 2).item(), places=5
        )

    def test_no_backprop_into_history(self):
        def fn(h, hist):
            return corrected(self.m, self.b, h, hist, 2, "combined")[0]

        g1, g2 = mx.grad(fn, argnums=(0, 1))(self.noisy, self.delta)
        self.assertEqual(mx.max(mx.abs(g1)).item(), 0.0)
        self.assertEqual(mx.max(mx.abs(g2)).item(), 0.0)

    def test_compile_keeps_pre_update_snapshot(self):
        m = self.m
        old = np.array(sketch(m)).copy()
        h = np.array(self.old[:2]).copy()
        expected, grad = self.grads("combined")
        opt = optim.AdamW(learning_rate=0.001, weight_decay=0.01, bias_correction=True)
        opt.init(m.parameters())
        step = make_step(m, opt, 2, "combined", True, True)
        val, new, saved = step(
            self.b, self.noisy, self.delta, mx.array(0.001, mx.float32)
        )
        mx.eval(m.parameters(), opt.state, val, new, saved)
        np.testing.assert_allclose(np.array(saved), old, atol=1e-7)
        np.testing.assert_allclose(np.array(new), h, atol=2e-6)
        self.assertAlmostEqual(val.item(), expected.item(), places=5)
        self.assertGreater(np.linalg.norm(np.array(sketch(m)) - old), 1e-6)
        self.assertTrue(mx.isfinite(vec(grad)).all().item())

    def test_causal_tail(self):
        x = self.b[:, :-1]
        z = self.m(x)
        alt = self.m(mx.concatenate([x[:, :6], (x[:, 6:] + 17) % 256], axis=1))
        np.testing.assert_allclose(np.array(z[:, :6]), np.array(alt[:, :6]), atol=1e-6)

    def test_audit_and_weights(self):
        y = audit(self.m, self.b, self.old, self.history, 2)
        self.assertLess(y["combined"]["tail"]["relative_l2"], 1e-5)
        _, a = fit(
            self.x[:16],
            self.x[16:],
            "combined",
            3,
            C,
            audit=True,
            schedule=[4, 1, 2, 4],
        )
        self.assertTrue(all(a["first_partial_changed"].values()))
        self.assertEqual([x["n"] for x in a["audits"]], [2, 4])
        self.assertGreater(a["epochs"][1]["history_bytes"], 0)

    def test_age_limit_and_no_partial_fallback(self):
        self.assertEqual(
            gate(C, dict(weights={"x": 0.0}, activation=0.0), C.max_age), 4
        )
        c = replace(C, max_age=1)
        m, r = fit(self.x[:16], self.x[16:], "combined", 5, c)
        ref, b = fit(self.x[:16], self.x[16:], "full", 5, c)
        self.assertEqual(r["init"], b["init"])
        np.testing.assert_allclose(
            np.array(vec(m.parameters())),
            np.array(vec(ref.parameters())),
            atol=5e-6,
            rtol=1e-4,
        )

    def test_late_cache_keeps_first_epochs_exact(self):
        cfg = replace(C, epochs=5, warm=3)
        _, a = fit(
            self.x[:16], self.x[16:], "combined", 3, cfg, schedule=[4, 4, 4, 1, 2]
        )
        _, b = fit(self.x[:16], self.x[16:], "full", 3, cfg)
        self.assertEqual(a["first_partial_epoch"], 4)
        self.assertEqual(a["epochs"][1]["history_bytes"], 0)
        self.assertGreater(a["epochs"][2]["history_bytes"], 0)
        for u, v in zip(a["epochs"][:3], b["epochs"][:3], strict=True):
            self.assertAlmostEqual(u["valid"]["bpb"], v["valid"]["bpb"], places=5)

    def test_reject_bad_inputs(self):
        for kwargs in ({"mix": -1.0}, {"shrink": 0}, {"schedule": [1, 2, 3]}):
            with self.assertRaises(ValueError):
                fit(self.x[:16], self.x[16:], "combined", 3, C, **kwargs)
        with self.assertRaises(ValueError):
            fit(self.x[:16], self.x[:3], "combined", 3, C)
        with self.assertRaises(ValueError):
            corrected(self.m, self.b, self.noisy, None, 2, "combined")


if __name__ == "__main__":
    unittest.main()
