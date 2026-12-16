import unittest
from dataclasses import replace

import numpy as np


class OptimizerTests(unittest.TestCase):
    def test_routing_and_learning_rates(self):
        import mlx.core as mx

        from count_train import WIDE
        from model import LM
        from optimizer_bench import Hybrid, hidden
        from train import flat

        weights = flat(LM(replace(WIDE, width=128)))
        selected = {k for k, w in weights.items() if hidden(k, w)}
        self.assertEqual(len(selected), 96)
        self.assertFalse(
            any("token" in k or "pos" in k or "head" in k for k in selected)
        )
        opt = Hybrid(0.0003)
        opt.learning_rate = mx.array(0.0001)
        self.assertAlmostEqual(opt.optimizers[0].learning_rate.item(), 0.002)
        self.assertAlmostEqual(opt.optimizers[1].learning_rate.item(), 0.0001)

    def test_paired_updates(self):
        from count_train import WIDE
        from optimizer_bench import fit
        from optimizer_design import ARMS, PEAK

        rows = np.random.default_rng(16).integers(0, 64, (9, 129), dtype=np.uint8)
        cfg = replace(WIDE, width=256, layers=6, split=4, batch=4, lr=PEAK)
        stats = {m: fit(rows[:-1], rows[-1:], m, 13, cfg)[1] for m in ARMS}
        self.assertEqual(len({s["base_init"] for s in stats.values()}), 1)
        self.assertEqual(len({s["epochs"][0]["order"] for s in stats.values()}), 1)
        self.assertEqual(len({s["final"] for s in stats.values()}), 4)
        for init in ("random", "adaptive"):
            self.assertEqual(
                stats[init + "-adamw"]["start"], stats[init + "-muon"]["start"]
            )
