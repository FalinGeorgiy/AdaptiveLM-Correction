"""Check the larger network on a modest width before the accelerator run."""

import unittest
from dataclasses import replace

import numpy as np

import context_init
import wide_init
from test_count_init import fixture


class WideTests(unittest.TestCase):
    def test_expansion_preserves_logits_and_spare_layer_learns(self):
        import mlx.core as mx
        import mlx.optimizers as optim

        from count_train import CONTEXT
        from model import LM, make_update

        x = fixture()
        small = LM(CONTEXT)
        large = LM(replace(CONTEXT, width=256, layers=7))
        context_init.initialize(small, x)
        wide_init.initialize(large, x)
        batch = mx.array(x[:2], mx.int32)
        a, b = [np.array(m(batch[:, :-1])) for m in (small, large)]
        np.testing.assert_allclose(a, b, atol=0.001)
        last = large.tail.layers[-1].linear2
        self.assertEqual(mx.abs(last.weight).max().item(), 0)
        opt = optim.AdamW(learning_rate=CONTEXT.lr)
        opt.init(large.trainable_parameters())
        update = make_update(large, opt, len(batch))
        loss = update(batch, None, mx.array(CONTEXT.lr))
        self.assertTrue(np.isfinite(loss.item()))
        self.assertGreater(mx.abs(last.weight).max().item(), 0)
