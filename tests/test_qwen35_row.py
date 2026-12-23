"""Check paired vocabulary repacking, interfaces and on-card comparisons."""

import json
from pathlib import Path
import unittest

import numpy as np

from conversion.g32e8 import encode
from conversion.graph import _layout
from conversion.qwen35 import fp32
from conversion.qwen35_greedy import top, select
from conversion.qwen35_head import SIZES, paired_weight
from conversion.qwen35_row import cast, expand, unpack, repack, LARGE
from conversion.xh2_link import link
from conversion.xh2_row import product


class RowHeadTest(unittest.TestCase):
    def test_weight_order(self):
        x = np.random.default_rng(176).normal(size=(4096, 1024)).astype("f")
        rows = (x.view("i4") >> 16).astype("i2")
        packed = paired_weight(rows)
        np.testing.assert_array_equal(
            unpack(packed).reshape(x.shape), encode(fp32(rows).astype("f2"))
        )
        with self.assertRaises(ValueError):
            unpack(packed[:-1])
        with self.assertRaises(ValueError):
            repack([packed])
        packed.fill(0)
        with self.assertRaises(ValueError):
            repack([packed] * 4)

    def test_interface(self):
        mm = product(LARGE)
        a, b = _layout(mm)
        self.assertEqual(a[0], _layout(cast())[1][0])
        greedy = top(SIZES, 131072, row=True)
        self.assertEqual(b, _layout(greedy)[0])
        self.assertEqual(b, _layout(expand())[0])
        self.assertEqual(_layout(expand())[1][0][1].shape, (1, LARGE))
        code = [cast(), mm, greedy, mm, greedy, select(2)]
        self.assertLess(
            len(link(code, indexed=True, reuse=True)), len(link(code, indexed=True))
        )
        for sizes, paired in ((SIZES, True), ((2048,), False)):
            with self.assertRaises(ValueError):
                top(sizes, 0, row=True, paired=paired)

    def test_board_runs(self):
        folder = Path(__file__).resolve().parents[1] / "conversion/baselines/m176"
        cases = json.loads((folder / "kernels.jsonl").read_text())
        self.assertEqual(
            [cases[k] for k in ("nan", "-inf", "inf", "last", "tie")],
            [-1, -1, -1, 147455, 131584],
        )
        for filename in ("greedy", "compact"):
            d = json.loads((folder / (filename + ".jsonl")).read_text())
            self.assertEqual(d["free_before"], d["free_after"])
            self.assertEqual([s["steps"] for s in d["specs"]], [749, 717])
            results = [r for ref in d["reference"] for r in ref["results"]]
            self.assertEqual(len(results), 8)
            for r in results:
                self.assertEqual(r["token"], r["expected"])
                self.assertLessEqual(r["rmse"], 0.03)
                self.assertGreaterEqual(r["cosine"], 0.9999)
            self.assertEqual(len(d["pairs"]), 8)
            for i, pair in enumerate(d["pairs"]):
                for key in ("tokens", "state"):
                    self.assertEqual(pair["original"][key], pair["scheduled"][key])
                    self.assertEqual(pair["scheduled"][key], d["full"][i % 2][key])
