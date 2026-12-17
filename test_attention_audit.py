"""Small regression fixtures for the execution diagnostic."""

import unittest

from attention_report import ORDER, STREAM, read_mode


def fixture():
    records = [["config", "math", 782903, STREAM, "2.6.0+cu124", "NVIDIA RTX A6000"]]
    for width in (24, 192, 256, 512):
        records.append(["attention", width, "example", [[True, True]] * 4, [0.0] * 4])
    for arm in ORDER:
        records.append(
            [
                "trial",
                dict(
                    arm=arm,
                    initial="a" * 64,
                    step8="b" * 64,
                    step48="c" * 64,
                    rng=[True, True],
                    captures=int(arm == "graph"),
                    loss=[2.0] * 48,
                    checks=[[t, 0, 0, 0] for t in (1, 8, 9, 48)],
                ),
            ]
        )
    return records + [["done", "math"]]


class DiagnosticRecords(unittest.TestCase):
    def test_hash_and_tensor_count_agree(self):
        r = fixture()
        self.assertTrue(
            all(k["final_equal"] for k in read_mode(iter(r), "math")["pairs"])
        )
        r[6][1]["step8"] = "e" * 64
        with self.assertRaises(ValueError):
            read_mode(iter(r), "math")
        r[6][1]["checks"][1][1] = 1
        self.assertFalse(read_mode(iter(r), "math")["pairs"][1]["before_capture_equal"])

    def test_isolated_gradient_check(self):
        r = fixture()
        r[3][4][-1] = 0.1
        with self.assertRaises(ValueError):
            read_mode(iter(r), "math")
        r[3][3][-1] = [True, False]
        d = read_mode(iter(r), "math")
        self.assertEqual(d["attention"][256]["gradient"], 3)

    def test_wrong_order_or_missing_capture(self):
        for k, v in (("captures", 0), ("arm", "eager")):
            r = fixture()
            r[6][1][k] = v
            with self.assertRaises(ValueError):
                read_mode(iter(r), "math")
