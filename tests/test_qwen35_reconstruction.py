"""Device projection reconstruction and M11.52 paired regression records."""

import json
from pathlib import Path
import unittest

from conversion.qwen35_greedy import top
from conversion.qwen35_head import SIZES, paired_join
from conversion.qwen35_mlp import mlp_pack
from conversion.qwen35_wide import tile
from conversion.xh2_link import _section


class ReconstructionTests(unittest.TestCase):
    def test_fused_instructions(self):
        def fused(blob):
            return [int(w) for w in _section(blob)[1] if int(w) & 127 == 0x43]

        self.assertFalse(fused(paired_join()))
        for blob, count in [
            (top(SIZES, 0, paired=True), 32),
            (top(SIZES, 0), 64),
            (tile(1024, 4, residual=True, sums=True), 32),
            (mlp_pack(), 16),
        ]:
            ops = fused(blob)
            self.assertEqual(len(ops), count)
            for word in ops:
                self.assertEqual(word >> 20 & 31, 6)
                self.assertEqual(word >> 27, word >> 7 & 31)

    def test_board(self):
        def read(name):
            p = Path(__file__).resolve().parents[1] / "conversion/baselines/m162"
            data = json.loads((p / (name + ".jsonl")).read_text())
            self.assertEqual(data["free_before"], data["free_after"])
            return data

        checks = read("kernels")
        for group in ("mlp", "swiglu"):
            self.assertEqual(len(checks[group]), 10)
            for case in checks[group]:
                self.assertTrue(case["guards"] and case["bitwise"])
        for case, start in zip(checks["greedy"], [0, 245760, 131072], strict=True):
            self.assertEqual(case["equal"], start)
            self.assertEqual(case["tie"], start + 2047)
            for mode in ("nan", "-inf", "inf"):
                self.assertEqual(case[mode], -1)

        result = read("greedy")
        self.assertEqual(len(result["pairs"]), 12)
        for pair in result["pairs"]:
            a, b = pair["original"], pair["scheduled"]
            for k in ("ids", "tokens", "state"):
                self.assertEqual(a[k], b[k])
            self.assertEqual(len(a["tokens"]), 32)
        refs = [r for ref in result["reference"] for r in ref["results"]]
        self.assertEqual(len(refs), 8)
        for row in refs:
            self.assertEqual(row["token"], row["expected"])
            self.assertLessEqual(row["rmse"], 0.03)
            self.assertGreaterEqual(row["cosine"], 0.9999)
