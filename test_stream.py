"""Small CPU functions and integration tests for the CUDA study."""

import unittest
from unittest.mock import patch

import numpy as np

import stream_plan as plan
from stream_data import stream

try:
    import torch
except ImportError:
    torch = None


class SamplerTests(unittest.TestCase):
    def test_file_boundaries_balanced_sets_and_deduplication(self):
        def files(root, source, download):
            # One shared row per file plus random rows. Row offsets remain
            # fixed, including after a duplicate is skipped.
            for j in range(120):
                seed = 1000 * int(source) + j
                b = np.random.default_rng(seed).bytes(129 * 130 + 12)
                yield f"{source}/file{j}.cc", bytes(129) + b

        with (
            patch("stream_data.SOURCES", "0123"),
            patch("stream_data.archive_files", files),
        ):
            a, x = stream(None)
            b, y = stream(None)
        self.assertEqual(x, y)
        self.assertEqual([len(v) for v in a.values()], [16384, 512, 1024, 1024])
        self.assertEqual(
            len(set(map(bytes, np.vstack(list(a.values()))))), sum(map(len, a.values()))
        )
        for k, rows in a.items():
            np.testing.assert_array_equal(rows, b[k])
        self.assertEqual(plan.BATCH * plan.STEPS, len(a["train"]))

    def test_orders(self):
        self.assertEqual(
            [x[0] for x in plan.ORDERS.values()], ["full", "grow", "grow", "full"]
        )
        self.assertEqual(plan.STEPS - plan.SWITCH, 512)
        self.assertEqual(len(plan.ORDERS), 4)


@unittest.skipIf(torch is None, "Install PyTorch for the depth-growth model checks")
class TorchTests(unittest.TestCase):
    def test_causal_predictions_and_exact_identity(self):
        from research import params
        from stream_bench import fingerprint
        from stream_model import StreamLM

        torch.manual_seed(77)
        model = StreamLM(32, 5, 2)
        torch.manual_seed(77)
        clone = StreamLM(32, 5, 2)
        self.assertEqual(fingerprint(model), fingerprint(clone))
        self.assertEqual(sum(p.numel() for p in model.parameters()), params(32, 5))
        x = torch.randint(256, (4, 24))
        y = x.clone()
        y[:, 11:] = 17
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x), clone(x, 2)))
            self.assertTrue(torch.equal(model(x)[:, :11], model(y)[:, :11]))

    def test_skip_preserves_state_and_new_blocks_learn(self):
        from stream_bench import rate
        from stream_model import StreamLM

        self.assertAlmostEqual(rate(128), 0.0003)
        self.assertAlmostEqual(rate(2048), 0.00003)
        torch.manual_seed(9)
        m = StreamLM(32, 5, 2)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0003)
        x = torch.randint(256, (2, 17))
        for depth in (2, 2, 5):
            opt.zero_grad(set_to_none=True)
            z = m(x[:, :-1], depth)
            torch.nn.functional.cross_entropy(
                z.flatten(0, 1), x[:, 1:].reshape(-1)
            ).backward()
            opt.step()
            if depth == 2:
                self.assertTrue(torch.equal(m(x), m(x, 2)))
                self.assertIsNone(m.blocks[2].down.weight.grad)
                self.assertNotIn(m.blocks[2].down.weight, opt.state)
        self.assertEqual(opt.state[m.blocks[0].down.weight]["step"], 3)
        for block in m.blocks[2:]:
            self.assertEqual(opt.state[block.down.weight]["step"], 1)
            self.assertGreater(block.down.weight.abs().max().item(), 0)
        self.assertFalse(torch.equal(m(x), m(x, 2)))

    def test_full_parameters_and_order(self):
        from stream_bench import batch_order
        from stream_model import StreamLM

        with torch.device("meta"):
            model = StreamLM()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 113849856)
        order = batch_order(plan.SEEDS[0], 16384)
        np.testing.assert_array_equal(np.sort(order), np.arange(16384))
        self.assertFalse(np.array_equal(order, batch_order(plan.SEEDS[1], 16384)))


class LocalTests(unittest.TestCase):
    def test_isolated_whole_batch_local_input(self):
        import tempfile
        from pathlib import Path

        from depth_data import local_rows

        with tempfile.TemporaryDirectory() as root:
            files = {}
            for i, k in enumerate(("train", "valid", "test")):
                path = Path(root) / (k + ".cc")
                path.write_bytes(
                    bytes(129)
                    + np.random.default_rng(i).bytes(129 * (1040 if i == 0 else 4) + 17)
                )
                files[k] = [path]
            sets = local_rows(files)
            self.assertEqual(list(map(len, sets.values())), [1040, 4, 4])
            with self.assertRaises(ValueError):
                local_rows(dict(files, test=files["valid"]))
            with self.assertRaises(ValueError):
                local_rows(dict(files, train=files["test"]))

    @unittest.skipIf(torch is None, "Install PyTorch for the checkpoint loader")
    def test_restore_guard_and_long_rate(self):
        import tempfile
        from pathlib import Path

        from depth_train import restore
        from stream_bench import fingerprint, rate
        from stream_model import StreamLM

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            m = StreamLM(32, 5, 2)
            torch.save(m.state_dict(), path)
            with patch("depth_train.StreamLM", lambda: StreamLM(32, 5, 2)):
                loaded = restore(path, fingerprint(m))
                self.assertEqual(fingerprint(m), fingerprint(loaded))
                with self.assertRaises(ValueError):
                    restore(path, "wrong")
        self.assertAlmostEqual(rate(4096, 4096), 0.00003)
        self.assertAlmostEqual(rate(128, 4096), 0.0003)


@unittest.skipIf(torch is None, "Install PyTorch for state cloning checks")
class ForkTests(unittest.TestCase):
    def test_isolated_adam_moments_and_rate_groups(self):
        import math

        from depth_fork import branch, multiplier, state_hash
        from stream_bench import fingerprint, optimizer, rate, update
        from stream_model import StreamLM

        torch.manual_seed(231)
        model = StreamLM(16, 16, 4)
        opt = optimizer(model)
        scaler = torch.amp.GradScaler("cpu", init_scale=512.0)
        batch = torch.randint(256, (2, 17))
        with patch("torch.autocast", return_value=torch.autocast("cpu", enabled=False)):
            update(model, opt, scaler, batch, 4, 1)
            prefix = (model, opt, scaler)
            original = fingerprint(model), state_hash(*prefix)
            tail = branch(*prefix)
            self.assertEqual(original, (fingerprint(tail[0]), state_hash(*tail)))
            factor = multiplier(1)
            self.assertAlmostEqual(factor, 1 / (128 * math.sqrt(12)))
            self.assertEqual(multiplier(128), multiplier(1024))
            self.assertRaises(ValueError, multiplier, 0)
            update(*tail, batch, 16, 2, new_factor=factor)
            self.assertEqual(original, (fingerprint(model), state_hash(*prefix)))
            self.assertNotEqual(original[0], fingerprint(tail[0]))
            for group in tail[1].param_groups:
                for v in group["params"]:
                    new = any(
                        v is param
                        for b in tail[0].blocks[4:]
                        for param in b.parameters()
                    )
                    self.assertEqual(group["lr"], rate(2) * (factor if new else 1.0))
                    self.assertEqual(tail[1].state[v]["step"].item(), 1 if new else 2)


class AutoTests(unittest.TestCase):
    def test_tracker_is_online_and_ignores_watch(self):
        import auto_plan as p

        rows = [dict(step=i * 256, signal=dict(bpb=3.0 - 0.01 * i)) for i in range(10)]
        self.assertIsNone(p.switch_at(rows[:-1]))
        self.assertEqual(p.switch_at(rows), 2304)
        rows[9]["signal"]["bpb"] = 1.5
        self.assertIsNone(p.switch_at(rows))
        rows[9]["step"] = 0
        self.assertRaises(ValueError, p.switch_at, rows)
        self.assertEqual(p.base_rate(128), p.base_rate(6144))
        self.assertAlmostEqual(p.base_rate(8192), 0.00003)
        self.assertAlmostEqual(p.factor(1, 16) * 128, p.factor(512, 16))
        self.assertLess(p.factor(1, 24), p.factor(1, 16))

    def test_crossing_needs_three_consecutive_checks(self):
        from auto_plan import crossing

        def curve(xs):
            return [
                dict(step=i * 256, watch=dict(bpb=v, accuracy=0.5))
                for i, v in enumerate(xs)
            ]

        four = curve([2] * 6)
        other = curve([2, 1.9, 1.9, 2, 1.9, 1.9])
        self.assertIsNone(crossing(other, four, 0))
        other[3]["watch"]["bpb"] = 1.99
        self.assertEqual(crossing(other, four, 0), 256)
        self.assertEqual(crossing(other, four, 512), 768)
        other[3]["watch"]["accuracy"] = 0.49
        self.assertIsNone(crossing(other, four, 0))

    @unittest.skipIf(torch is None, "Install PyTorch for optimizer checks")
    def test_auto_updates_only_after_signal(self):
        import auto_plan as p
        from auto_train import make_optimizer, step, verify_counts
        from stream_model import StreamLM

        m = StreamLM(16, 6, 4)
        opt = make_optimizer(m)
        scaler = torch.amp.GradScaler("cpu", init_scale=512.0)
        rows = torch.randint(256, (2, 17))
        with patch("torch.autocast", return_value=torch.autocast("cpu", enabled=False)):
            step(m, opt, scaler, rows, 1, None)
            step(m, opt, scaler, rows, 2, 2)
            self.assertNotIn(m.blocks[-1].out.weight, opt.state)
            step(m, opt, scaler, rows, 3, 2)
            for g in opt.param_groups:
                self.assertAlmostEqual(
                    g["lr"],
                    p.base_rate(3) * (p.factor(1, 6) if g.get("new_block") else 1),
                )
            step(m, opt, scaler, rows, 4, 2)
        with patch.object(p, "STEPS", 4):
            verify_counts(m, opt, 2)
            self.assertRaises(ValueError, verify_counts, m, opt, 1)


@unittest.skipIf(torch is None, "Install PyTorch for state recovery checks")
class RecoveryTests(unittest.TestCase):
    def test_interrupted_triplet_matches_continuous_training(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        import auto_plan as p
        import recovery_train as runner
        from stream_bench import fingerprint

        rng = np.random.default_rng(42)
        arrays = {
            k: rng.integers(256, size=(n, 129), dtype=np.uint8)
            for k, n in [("train", 64), ("watch", 2), ("signal", 2), ("test", 2)]
        }

        def score(m, v):
            with torch.no_grad():
                logits = m(v[:, :-1])
                labels = v[:, 1:]
                nll = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), labels.reshape(-1)
                )
                return dict(
                    bpb=float(nll.item() / np.log(2)),
                    accuracy=(logits.argmax(-1) == labels).float().mean().item(),
                    tokens=labels.numel(),
                )

        cpu_scaler = torch.amp.GradScaler
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for k, v in dict(
                STEPS=8,
                CHECK=2,
                HISTORY=2,
                MIN_STEP=2,
                THRESHOLD=20.0,
                SHAPES={"114M": (16, 6)},
            ).items():
                stack.enter_context(patch.object(p, k, v))
            api = SimpleNamespace(
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    get_device_name=lambda: "test",
                    empty_cache=lambda: None,
                ),
                amp=SimpleNamespace(
                    GradScaler=lambda device, **kw: cpu_scaler("cpu", **kw)
                ),
                __version__=torch.__version__,
                version=torch.version,
                manual_seed=torch.manual_seed,
                load=torch.load,
                save=torch.save,
            )
            stack.enter_context(patch.object(runner, "torch", api))
            stack.enter_context(patch.object(torch.nn.Module, "cuda", lambda m: m))
            stack.enter_context(
                patch.object(
                    torch, "autocast", lambda *a, **kw: contextlib.nullcontext()
                )
            )
            stack.enter_context(
                patch.object(
                    runner,
                    "device_rows",
                    lambda rows: torch.tensor(rows, dtype=torch.long),
                )
            )
            stack.enter_context(patch.object(runner, "score", score))
            stack.enter_context(
                patch.object(runner, "inputs", return_value=(arrays, {}))
            )

            def execute(root, pause, seed=555):
                runner.run(None, False, root, "114M", seed, 4, pause)

            root = Path(td) / "resume"
            execute(root, True)
            self.assertTrue((root / "auto/progress.pt").exists())
            self.assertRaises(ValueError, execute, root, False, 556)
            self.assertFalse((root / "quality.json").exists())
            execute(root, False)
            control = Path(td) / "reference"
            execute(control, False)
            self.assertEqual(
                (root / "quality.json").read_bytes(),
                (control / "quality.json").read_bytes(),
            )
            self.assertEqual(
                json.loads((root / "quality.json").read_bytes())["results"]["auto"][
                    "switch"
                ],
                4,
            )
            self.assertFalse(list(root.glob("*/progress.pt")))
            for arm in p.ORDER:
                self.assertEqual(
                    (root / arm / "completed.json").read_bytes(),
                    (control / arm / "completed.json").read_bytes(),
                )
                log = json.loads((root / arm / "completed.json").read_bytes())
                m = runner.restore(root / arm / "weights.pt", (16, 6), log["final"])
                self.assertEqual(fingerprint(m), log["final"])


@unittest.skipIf(torch is None, "Install PyTorch for state-fork checks")
class SmallBranchesTests(unittest.TestCase):
    def test_exact_restore_and_online_accounting(self):
        import random
        from contextlib import nullcontext
        from time import perf_counter

        import small_controller as c
        from small_frontier import step_flops
        from stream_bench import fingerprint

        for d in c.NEXT:
            self.assertEqual(step_flops(d), c.work(d))
        with (
            patch.object(c.p, "WIDTH", 16),
            patch.object(c.p, "BATCH", 2),
            patch.object(c, "SHORT", 3),
            patch.object(c, "LONG", 6),
            patch.object(c, "sync", perf_counter),
            patch.object(torch.nn.Module, "cuda", lambda m: m),
            patch.object(torch, "autocast", lambda *a, **k: nullcontext()),
            patch.object(
                c, "optimizer", lambda m: torch.optim.AdamW(m.parameters(), lr=0.001)
            ),
        ):
            batches = torch.randint(256, (10, 2, 129))
            branch = c.Branches(batches, batches[0])
            branch.advance(4, 2)
            start = branch.snapshot()
            origin = fingerprint(branch.net)
            expected = (random.random(), np.random.random(), torch.rand(1).item())
            branch.restore(start)
            ref = branch.fork(offline=True)
            self.assertEqual(ref["retained"], 0)
            self.assertEqual(fingerprint(branch.net), origin)
            self.assertEqual(
                (random.random(), np.random.random(), torch.rand(1).item()), expected
            )
            self.assertEqual(branch.cursor, 2)
            for k, values in start[1]["state"].items():
                for v, tensor in values.items():
                    self.assertTrue(
                        torch.equal(tensor, branch.opt.state_dict()["state"][k][v])
                    )
            alt = branch.fork(offline=True, reverse=True)
            self.assertEqual(alt["choices"], ref["choices"])
            for horizon in (3, 6):
                for d in (4, 6):
                    self.assertEqual(
                        alt["probes"][horizon][d]["bpb"],
                        ref["probes"][horizon][d]["bpb"],
                    )
            for grow in (True, False):
                branch.restore(start)
                with patch.object(c, "prefer", return_value=grow):
                    row = branch.fork(offline=False)
                d = 6 if grow else 4
                self.assertEqual(row["executed"], sum(c.limits(4, 3).values()))
                self.assertEqual(row["retained"], c.limits(4, 3)[d])
                self.assertEqual(branch.cursor, 2 + row["retained"])
                self.assertEqual(branch.depth, d)
                digest = fingerprint(branch.net)
                branch.restore(start)
                branch.advance(d, row["retained"])
                self.assertEqual(fingerprint(branch.net), digest)
            branch.restore(start)
            with patch.object(c, "prefer", side_effect=ValueError("injected")):
                self.assertRaises(ValueError, branch.fork, offline=False)
            self.assertEqual(branch.cursor, 2)
            self.assertEqual(fingerprint(branch.net), origin)


@unittest.skipIf(torch is None, "Install PyTorch for parameter-group checks")
class SmallRateGroupTests(unittest.TestCase):
    def test_age_groups_cover_all_parameters_once(self):
        import small_plan as p
        from small_train import model, optimizer

        with patch.object(p, "WIDTH", 16):
            net = model()
            for arm in (*p.ARMS, *p.LOCAL, *p.BACKENDS):
                opt = optimizer(net, arm)
                assigned = [
                    (id(v), g.get("start", 0))
                    for g in opt.param_groups
                    for v in g["params"]
                ]
                self.assertEqual(len(assigned), len(list(net.parameters())))
                mapping = dict(assigned)
                for name, param in net.named_parameters():
                    start = 0
                    if arm in p.LOCAL and name.startswith("blocks."):
                        start = p.STEPS - p.count(arm, int(name.split(".")[1]))
                    self.assertEqual(mapping[id(param)], start)


@unittest.skipIf(torch is None, "Install PyTorch for selective update checks")
class SelectiveTrainingTests(unittest.TestCase):
    def test_token_shape_and_causality(self):
        from selective_tokens import TokenLM

        with torch.device("meta"):
            net = TokenLM()
        self.assertEqual(sum(v.numel() for v in net.parameters()), 297344256)
        net = TokenLM(44, 5)
        ids = torch.tensor([[77, 0, 4095, 38, -100, -100]])
        with torch.no_grad():
            z = net(ids)
            self.assertTrue(torch.equal(z, net(ids, 4)))
            self.assertTrue(
                torch.equal(
                    z[:, :4], net(ids.clamp_min(4).masked_fill(ids == 0, 0))[:, :4]
                )
            )
            self.assertEqual(tuple(z.shape), (1, 6, 4096))

    def test_switch_freezes_weights_and_moments(self):
        from selective_train import freeze_prefix, verify
        from stream_model import StreamLM

        net = StreamLM(8, 12, 4)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        x = torch.tensor([[7, 1, 55, 3]])
        for i in range(8):
            opt.zero_grad(set_to_none=True)
            if i == 1:
                freeze_prefix(net)
                weights = [
                    (v, v.detach().clone(), opt.state[v]["exp_avg"].clone())
                    for v in net.parameters()
                    if not v.requires_grad
                ]
                active = net.blocks[10].out.weight.detach().clone()
            net(x).square().mean().backward()
            opt.step()
        for v, w, m in weights:
            self.assertIsNone(v.grad)
            self.assertTrue(torch.equal(v, w))
            self.assertTrue(torch.equal(opt.state[v]["exp_avg"], m))
        self.assertFalse(torch.equal(net.blocks[10].out.weight, active))
        verify(net, opt, "freeze", 8)


@unittest.skipIf(torch is None, "Install PyTorch for routing checks")
class RoutingTests(unittest.TestCase):
    def test_exact_packing_even_when_experts_are_empty(self):
        from moe_train import TILE, layout

        for ids in (
            torch.zeros(128, dtype=torch.long),
            torch.arange(128) % 4,
            torch.tensor([2] * 95 + [0] * 32 + [1]),
        ):
            counts, positions, groups = layout(ids)
            self.assertEqual(len(torch.unique(positions)), len(ids))
            self.assertTrue(torch.equal(groups[positions // TILE], ids))
            self.assertEqual(counts.tolist(), torch.bincount(ids, minlength=4).tolist())
            self.assertTrue(set(groups.tolist()) <= set(ids.tolist()))

    def test_selected_only_matches_explicit_forward_and_gradients(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self.compare_dispatch(tied)

    def compare_dispatch(self, tied):
        from moe_train import Mixture
        from stream_model import Block

        torch.manual_seed(19)
        ff = Mixture(Block(8, False)).double()
        if tied:
            with torch.no_grad():
                ff.router.weight.zero_()
        x = torch.randn(2, 32, 8, dtype=torch.float64, requires_grad=True)
        y = ff(x)
        flat = x.reshape(-1, 8)
        prob = ff.router(flat).float().softmax(-1)
        ids = prob.argmax(-1)
        shared = ff.shared_down(torch.nn.functional.gelu(ff.shared_up(flat)))
        pieces = []
        for i, k in enumerate(ids.tolist()):
            z = torch.nn.functional.gelu(flat[i] @ ff.up[k]) @ ff.down[k]
            pieces.append(z * prob[i, k].double())
        expected = (shared + torch.stack(pieces)).view_as(y)
        torch.testing.assert_close(y, expected)
        args = [x, *ff.parameters()]
        upstream = torch.randn_like(y)
        grads = torch.autograd.grad(y, args, upstream)
        ref = torch.autograd.grad(expected, args, upstream)
        if tied:
            self.assertEqual(ff.load.tolist(), [64, 0, 0, 0])
            for v, grad in zip(args, grads, strict=True):
                if v is ff.up or v is ff.down:
                    self.assertEqual(int(grad[1:].count_nonzero()), 0)
        for actual, want in zip(grads, ref, strict=True):
            torch.testing.assert_close(actual, want)
        self.assertGreater(
            float(
                grads[
                    1 + [id(a) for a in ff.parameters()].index(id(ff.router.weight))
                ].norm()
            ),
            0,
        )
        self.assertEqual(ff.load.tolist(), torch.bincount(ids, minlength=4).tolist())
        with torch.no_grad():
            ff(x)
        self.assertEqual(int(ff.load.sum()), 64)

    def test_resident_size(self):
        import moe_schedule as m
        from moe_train import ExpertBlock
        from stream_model import StreamLM

        net = StreamLM(64, 12, 4)
        self.assertEqual(sum(v.numel() for v in net.parameters()), m.size("D12")[0])
        net.blocks = torch.nn.ModuleList(ExpertBlock(b) for b in net.blocks)
        self.assertEqual(sum(v.numel() for v in net.parameters()), m.size("M12")[0])


@unittest.skipIf(torch is None, "Install PyTorch for gradient routing checks")
class CoherenceTests(unittest.TestCase):
    def test_moment_subtraction_removes_old_routes(self):
        from gradient_train import Routed, coherence, snapshot

        net = Routed(8, 6, 4)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001, betas=(0.9, 0.95))

        def step(sign):
            for i, b in enumerate(net.blocks):
                for v in (b.out.weight, b.down.weight):
                    v.grad = torch.full_like(v, sign if i == 1 else 1.0)
            opt.step()

        step(9.0)
        prior = snapshot(net, opt)
        for j in range(16):
            step((-1.0) ** j)
        scores = coherence(net, opt, prior, 16)
        self.assertAlmostEqual(scores[0], 1.0, places=5)
        self.assertAlmostEqual(scores[1], ((1 - 0.9) / (1 + 0.9)) ** 2, places=5)

    def test_sparse_gradients_and_export(self):
        import os
        import tempfile

        from gradient_train import CodeNet, export, hash_state, verify

        net = CodeNet(128, 5)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
        batch = torch.randint(0, 200, (2, 6))
        net(batch, (0, 3)).square().mean().backward()
        opt.step()
        verify(net, opt, [1, 0, 0, 1, 0], 1)
        for i, b in enumerate(net.blocks):
            self.assertEqual(b.out.weight.grad is not None, i in (0, 3))
        sha = hash_state(net.state_dict())

        def measure(model, signal, d):
            with torch.no_grad():
                return float(model(signal, d).sum())

        with tempfile.TemporaryDirectory() as td:
            old = os.getcwd()
            try:
                os.chdir(td)
                self.assertEqual(
                    export(net, batch, 5, measure(net, batch, 5), measure), sha
                )
                self.assertEqual(hash_state(net.state_dict()), sha)
            finally:
                os.chdir(old)

    def test_meta_counts(self):
        import gradient_plan as g
        from gradient_train import initialize

        with torch.device("meta"):
            for size, (_, d, *_) in g.SIZES.items():
                net = initialize(size)
                self.assertEqual(
                    sum(v.numel() for v in net.parameters()), g.param_count(size, d)
                )


@unittest.skipIf(torch is None, "Install PyTorch for tall network checks")
class TallChecks(unittest.TestCase):
    def test_actual_shape_and_identity(self):
        import tall_plan as t
        from tall_model import BATCH, DEPTH, FIXED, WIDTH, N, Tall

        with torch.device("meta"):
            net = Tall()
            self.assertEqual(sum(v.numel() for v in net.parameters()), 32223360)
            self.assertEqual(
                tuple(net(torch.zeros((2, 6), dtype=torch.long), 24).shape),
                (2, 6, 4096),
            )
        self.assertEqual((DEPTH, WIDTH, BATCH, N), (t.DEPTH, t.WIDTH, t.BATCH, t.N))
        self.assertEqual(tuple(map(str, FIXED)), t.FIXED)
        with torch.no_grad():
            net = Tall()
            a = torch.tensor([[15, 1, 7, 22]])
            self.assertTrue(torch.equal(net(a, 4), net(a, 24)))
