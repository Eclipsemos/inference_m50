"""Check the archived matched workloads without an M50 or its SDK."""

import unittest
from collections import Counter

from conversion.independent import board, choices, direct


class BoardComparison(unittest.TestCase):
    def test_direct_comparison(self):
        results = direct.summary()
        self.assertEqual(len(results), 7)
        for row in results.values():
            self.assertTrue(all(v > 0 for v in row.values()))

    def test_balanced_choices(self):
        items = list(choices.questions())
        self.assertEqual(len({item["prompt"] for item in items}), 128)
        self.assertEqual(len(items), 128)
        counts = Counter((item["task"], item["key"]) for item in items)
        self.assertEqual(len(counts), 32)
        self.assertEqual(set(counts.values()), {4})
        self.assertEqual(
            choices.digest(items),
            "52f7d2a77fd9e6ebc08f2939691f053a20b75d65978db0021b44822ff1bc5dc2",
        )

    def test_token_weighted_perplexity(self):
        rows = [
            dict(tokens=1, hits=0, nll=4),
            dict(tokens=3, hits=2, nll=0),
        ]
        totals = board.aggregate(rows)
        self.assertAlmostEqual(totals["ppl"], 2.718281828)
        self.assertEqual(totals["hits"], 2)

    def test_matched_board_runs(self):
        result = board.report()
        pairs = result["choice_pairs"]
        self.assertEqual(sum(pairs.values()), 128)
        for name in ("intel", "astra", "official"):
            entry = result[name]
            self.assertEqual(entry["short"]["tokens"], 172)
            self.assertEqual(entry["extended"]["tokens"], 1282)
            self.assertEqual(entry["combined"]["tokens"], 1454)
            if name == "official":
                continue
            self.assertEqual(entry["choices"]["correct"], pairs["both"] + pairs[name])
            vs = result[f"{name}_official_pairs"]
            self.assertEqual(sum(vs.values()), 128)
            self.assertEqual(entry["choices"]["correct"], vs["both"] + vs[name])
            self.assertEqual(
                result["official"]["choices"]["correct"], vs["both"] + vs["official"]
            )
            self.assertEqual(len(entry["server"]["decode_medians"]), 2)
            self.assertGreater(entry["server"]["samples"], 0)
