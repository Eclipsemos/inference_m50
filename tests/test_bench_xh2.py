import json
from pathlib import Path
from statistics import median
import unittest

from conversion.bench_xh2 import sample


class Bench(unittest.TestCase):
    def test_warmup(self):
        calls = []
        result = sample(lambda: calls.append(1), 5)
        self.assertEqual((len(calls), len(result)), (8, 5))

    def test_board(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m71/sathex.jsonl"
        )
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(
                [x["bytes"] for x in r["transfer_ns"]], [4096, 1 << 20, 8 << 20]
            )
            for x in r["transfer_ns"]:
                for k in ("d2h", "d2d", "h2d"):
                    self.assertEqual(len(x[k]), 21)
                    self.assertGreater(min(x[k]), 0)
            self.assertEqual(
                [p["shape"][0] for p in r["products_ns"]], [1, 4, 16, 64, 2048, 4096]
            )
            for p, ref in zip(r["products_ns"], rows[0]["products_ns"], strict=True):
                m, k, n = p["shape"]
                self.assertEqual((len(p["one"]), len(p["eight"])), (21, 21))
                self.assertEqual(p["ops"], 2 * m * k * n)
                self.assertAlmostEqual(
                    p["useful_tflops"], 2 * m * k * n * 8 / median(p["eight"]) / 1000
                )
                self.assertEqual(p["output"], ref["output"])
            self.assertEqual([x["mode"] for x in r["conv"]], ["bfp16", "int8"])
            for x in r["conv"]:
                self.assertFalse(x["te_only"])
                self.assertEqual(x["sparse"], x["mode"] == "int8")
                self.assertAlmostEqual(
                    x["median_trillion_ops_per_s_to_sync"],
                    x["ops_per_sample"] * 64 / 1e12 / median(x["seconds_to_sync"]),
                )
