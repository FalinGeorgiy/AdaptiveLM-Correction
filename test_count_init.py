"""Small, offline checks of the count initializer and the ordinary LM it produces."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from count_init import CODES, factor, previous_codes, transitions


def fixture():
    rng = np.random.default_rng(16)
    rows = rng.integers(0, 6, size=(24, 129), dtype=np.uint8)
    rows[:, 2::3] = (rows[:, 0::3] + rows[:, 1::3]) % 6
    return rows


class TableTests(unittest.TestCase):
    def test_no_cross_window_transitions(self):
        rows = np.array([[2] * 129, [3] * 129], dtype=np.uint8)
        ids, _, _, p = transitions(rows)
        expected = np.full(256, 0.5)
        expected[[2, 3]] += 128
        expected *= 32 / expected.sum()
        expected[2] += 128
        np.testing.assert_allclose(p[ids[2]], expected / 160)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertTrue((p > 0).all())
        for a, b in zip(transitions(rows), transitions(rows[::-1]), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_flat_logits_have_a_finite_readout(self):
        with np.errstate(all="raise"):
            h, w = factor(np.full((512, 256), 1 / 256))
        np.testing.assert_allclose(np.linalg.norm(h, axis=-1), 1)
        np.testing.assert_allclose(h @ w.T, 0)

    def test_code_separation_and_factor_norms(self):
        code = previous_codes()
        np.testing.assert_allclose(np.linalg.norm(code, axis=1), 1)
        self.assertLessEqual(np.max(code @ code.T - np.eye(CODES)), 0.500001)
        probs = transitions(fixture())[-1]
        h, w = factor(probs)
        np.testing.assert_allclose(np.linalg.norm(h, axis=-1), 1)
        reconstructed = np.exp(h @ w.T)
        reconstructed /= reconstructed.sum(1, keepdims=True)
        np.testing.assert_allclose(reconstructed, probs, atol=1e-8)

    def test_input_contract(self):
        for x in (fixture()[:0], fixture()[:, :128], fixture().astype(np.int32)):
            with self.assertRaises(ValueError):
                transitions(x)


class NetworkTests(unittest.TestCase):
    def test_causal_predictions_and_standard_checkpoint(self):
        import mlx.core as mx

        from count_init import initialize
        from count_train import COUNT
        from local import restore
        from model import LM
        from train import digest, flat

        x = fixture()
        m = LM(COUNT)
        before = {k: v.shape for k, v in flat(m).items()}
        initialize(m, x)
        self.assertEqual(before, {k: v.shape for k, v in flat(m).items()})
        self.assertEqual(sum(v.size for v in flat(m).values()), 1268736)
        probe = x[:2, :-1].copy()
        ids, a, b, p = transitions(x)
        lookup = np.broadcast_to(np.arange(CODES), (CODES, CODES)).copy()
        lookup[a, b] = np.arange(CODES, len(p))
        tokens = ids[probe]
        idx = tokens.copy()
        idx[:, 1:] = lookup[tokens[:, :-1], tokens[:, 1:]]

        def predict(model):
            return np.array(mx.softmax(model(mx.array(probe, mx.int32)), axis=-1))

        z = predict(m)
        self.assertLess(np.abs(z - p[idx]).max(), 0.001)
        probe[:, 48:] = 17
        np.testing.assert_allclose(predict(m)[:, :48], z[:, :48], atol=2e-6)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.safetensors"
            mx.save_safetensors(str(path), flat(m))
            restored = restore(COUNT, path, digest(flat(m)))
            np.testing.assert_allclose(predict(restored), predict(m), atol=2e-6)
