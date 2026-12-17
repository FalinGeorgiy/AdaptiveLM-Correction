"""Small, offline checks of replay evidence and controller accounting."""

import math
import unittest

import small_plan as p
from replay_depth_report import NEXT, probe
from replay_report import paired_interval
from small_frontier import step_flops


class FreshTests(unittest.TestCase):
    def test_log_interval_is_paired(self):
        for v in (1, 2, 4):
            self.assertEqual(paired_interval([v] * 3), (v, v, v))
        m, lo, hi = paired_interval([2, 4, 8])
        self.assertAlmostEqual(m, 4)
        self.assertAlmostEqual(lo * hi, m * m)
        with self.assertRaises(ValueError):
            paired_interval([2, math.inf, 8])

    def test_probe_charges_both_paths(self):
        for d, new in NEXT.items():
            n = 64 * step_flops(d) // step_flops(new)
            trials = {
                str(k): dict(accuracy=0.7, bpb=loss, updates=m, flops=m * step_flops(k))
                for k, m, loss in ((d, 64, 1.9), (new, n, 1.8))
            }
            args = ["probe", 2048, d, new, 64 + n, n, 1.2, {"64": trials}]
            self.assertEqual(probe(args, 2048, d, 2.0), (new, 64, 1.2))
            trials[str(new)]["accuracy"] = 0.69
            with self.assertRaises(ValueError):
                probe(args, 2048, d, 2.0)
            args[3], args[5] = d, 64
            self.assertEqual(probe(args, 2048, d, 2.0), (d, n, 1.2))
            args[4] = 64
            with self.assertRaises(ValueError):
                probe(args, 2048, d, 2.0)

    def test_schedule_boundaries(self):
        for arm in (*p.GROWTH, *p.LOCAL):
            for i, d in p.SCHEDULES[arm]:
                self.assertEqual(p.active(arm, i + 1), d)
                if i:
                    self.assertLess(p.active(arm, i), d)


class GraphStateTests(unittest.TestCase):
    def test_graph_reset_and_input_refresh_after_activation(self):
        import sys
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

        class Buffer:
            def fill_(self, x):
                self.value = x

            def copy_(self, batch):
                self.value = batch.value

            def clone(self):
                other = Buffer()
                other.copy_(self)
                return other

        events = []
        cuda = SimpleNamespace(
            current_stream=lambda: None,
            graph=lambda graph, stream: nullcontext(),
            CUDAGraph=lambda: SimpleNamespace(replay=lambda: events.append("replay")),
        )
        fake = SimpleNamespace(cuda=cuda, zeros=lambda *a, **kw: Buffer())
        trainer = SimpleNamespace(
            batch_step=lambda net, opt, batch, depth: events.append(depth)
        )
        modules = dict(torch=fake, small_train=trainer)
        with patch.dict(sys.modules, modules):
            sys.modules.pop("replay_steps", None)
            from replay_steps import ActiveGraph

            opt = SimpleNamespace(
                param_groups=[{}, {"start": 10}], zero_grad=lambda **kw: None
            )
            runner = ActiveGraph(None, opt)
            rows = Buffer()
            for step in range(1, 21):
                rows.value = step
                runner(rows, step, 4 if step <= 10 else 6)
                if step == 10:
                    self.assertEqual(runner.static.value, 10)
                    self.assertEqual(opt.param_groups[1]["lr"].value, 0)
                if step == 11:
                    self.assertIsNone(runner.graph)
                    self.assertEqual(opt.param_groups[1]["lr"].value, p.PEAK / p.WARM)
            self.assertEqual(runner.captures, 2)
            self.assertEqual(runner.static.value, 20)
            self.assertEqual(events.count(4), 9)
            self.assertEqual(events.count(6), 9)
            self.assertEqual(events.count("replay"), 4)


class CompletedPairTests(unittest.TestCase):
    def test_exact_weights_and_all_segments(self):
        from pathlib import Path

        from replay_report import read_pairs

        pairs = read_pairs(Path(__file__).parent / "contexts" / "replay")
        self.assertEqual(len(pairs), 3)
        for row in pairs:
            for k in ("train", "bpb", "accuracy"):
                self.assertEqual(row["match"][k], 24)
            self.assertTrue(row["match"]["final"])
        self.assertEqual([row["match"]["target"] for row in pairs], [None, True, True])
