"""Integration tests for the sampling trainer and offline report."""

import unittest
from copy import deepcopy
from xml.etree import ElementTree

import numpy as np

from model import Config
from sampling_bench import fit_sampled
from sampling_plot import chart
from sampling_report import METHODS, extract, summarize
from train import fit


class SampleTrainingTests(unittest.TestCase):
    def setUp(self):
        self.c = Config(
            width=16, layers=3, split=2, context=12, batch=8, warm=2, epochs=4
        )
        rows = np.random.default_rng(42).integers(256, size=(24, 13), dtype=np.uint8)
        self.x, self.v = rows[:16], rows[16:]

    def test_reference_and_paired_warmup(self):
        _, ref = fit(self.x, self.v, "full", 7, self.c)
        trials = {}
        for mode in METHODS:
            _, record = fit_sampled(self.x, self.v, mode, 7, self.c)
            trials[mode] = record
            self.assertEqual(ref["init"], record["init"])
            self.assertEqual(record["steps"], 8)
            self.assertEqual(trials["full"]["order"], record["order"])
            n = 4 if mode == "full" else 2
            for i in range(n):
                self.assertAlmostEqual(
                    ref["epochs"][i]["valid"]["bpb"],
                    record["epochs"][i]["valid"]["bpb"],
                    delta=1e-5,
                )
            self.assertEqual(
                [e["targets"] for e in record["epochs"]],
                [192] * 4 if mode == "full" else [192, 192, 144, 144],
            )
        _, replay = fit_sampled(self.x, self.v, "full", 7, self.c, diagnostic=True)
        self.assertEqual(replay["step"], 5)
        for group in replay["audit"].values():
            self.assertEqual(len(group["errors"]), 4)
            self.assertLess(group["mean_gradient_error"], 2e-5)

    def test_reject_overlap_and_unknown_method(self):
        with self.assertRaises(ValueError):
            fit_sampled(self.x, self.x[:8], "balanced", 7, self.c)
        with self.assertRaises(ValueError):
            fit_sampled(self.x, self.v, "other", 7, self.c)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(
            seed=631,
            init="weights",
            order="groups",
            split="a",
            steps=96,
            test=dict(bpb=3.0),
            method="full",
            elapsed_s=12.1,
            epochs=[
                dict(
                    epoch=i,
                    elapsed_s=float(i),
                    selection_s=0,
                    valid=dict(bpb=5 - i / 8),
                    targets=32768,
                )
                for i in range(1, 13)
            ],
        )
        self.log = deepcopy(self.ref)
        self.log["method"] = "balanced"
        for e in self.log["epochs"][3:]:
            e["targets"] = 24576

    def test_miss_not_counted_as_hit(self):
        hit = extract(self.log, self.ref, "balanced", 4.0)
        miss = extract(self.log, self.ref, "balanced", 3.0)
        self.assertEqual(hit["hit_epoch"], 8)
        self.assertEqual(hit["hit_targets"], 3 * 32768 + 5 * 24576)
        self.assertEqual(miss["targets"], 319488)
        self.assertIsNone(miss["hit_targets"])
        self.assertIsNone(miss["hit_s"])
        arms = [dict(arms=dict(balanced=v)) for v in [hit, miss, hit]]
        s = summarize(arms, "balanced")
        self.assertEqual(s["hits"], 2)
        self.assertIsNone(s["hit_s"])
        svg = chart(
            [dict(arms=dict(full=hit, uniform=hit, balanced=miss), split="a", seed=631)]
        )
        self.assertEqual(svg.count(">Miss<"), 2)
        ElementTree.fromstring(svg)

    def test_broken_pairs_rejected(self):
        for key, val in (("order", "changed"), ("init", "changed"), ("steps", 95)):
            with self.assertRaises(ValueError):
                extract({**self.log, key: val}, self.ref, "balanced", 4.0)
        self.log["epochs"][3]["targets"] = 32768
        with self.assertRaises(ValueError):
            extract(self.log, self.ref, "balanced", 4.0)
