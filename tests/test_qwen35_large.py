import json
from pathlib import Path
import unittest

from conversion.graph import _layout
from conversion.qwen35 import validate, VOCAB
from conversion.qwen35_kernels import lookup
from conversion.qwen35_te import reduce_tile
from conversion.qwen35_fused import rms

ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines"


class Qwen2B(unittest.TestCase):
    def test_architecture(self):
        cfg = json.loads((ROOT / "m61/fixture.json").read_text())["text_config"]
        with self.assertRaises(ValueError):
            validate(dict(cfg, hidden_size=2048))
        validate(dict(cfg, hidden_size=2048, intermediate_size=6144))
        self.assertEqual(_layout(lookup(VOCAB, 2048))[0][1][1].size, VOCAB * 2048 * 2)
        self.assertEqual(_layout(rms((1, 2048)))[1][0][1].shape, (1, 2048))
        self.assertEqual(len(_layout(reduce_tile(2048, 6))[0]), 6)

    def test_full(self):
        split = json.loads((ROOT / "m78/split.jsonl").read_text())
        single = json.loads((ROOT / "m78/sathex.jsonl").read_text())
        self.assertEqual(split["boundary"], 14)
        self.assertEqual(single["steps"], 2036)
        self.assertEqual(sum(p["steps"] for p in split["parts"]), single["steps"])
        self.assertEqual(single["constant_bytes"], 8542060288)
        for row in (split, single):
            self.assertEqual(row["free_before"], row["free_after"])
        self.assertTrue(all(t["bytes"] == 8192 for t in split["transfers"]))
        self.assertEqual(len(split["transfers"]), 12)
        targets = [[11751, 13, 198], [98116, 3709, 98116]]
        for a, b, want in zip(
            single["samples"], split["samples"], targets, strict=True
        ):
            self.assertEqual(a["ids"], b["ids"])
            self.assertEqual([s["token"] for s in a["results"]], want)
            for s, t in zip(a["results"], b["results"], strict=True):
                self.assertEqual(s["token"], s["expected"])
                for key in ("token", "expected", "peak", "cosine", "rmse"):
                    self.assertEqual(s[key], t[key])
                self.assertLess(s["rmse"], 0.03)
                self.assertGreater(s["cosine"], 0.9999)
