"""CPU checks for the natural-text calibration split and evaluation archive."""

import json
import unittest

from conversion.independent.corpus import windows
from conversion.independent.routed_report import report
from conversion.independent.summarize import base


class RoutedComparison(unittest.TestCase):
    def test_split(self):
        lines = [json.dumps({"text": "x" * i + str(i)}) for i in range(2, 40)]

        def encode(s):
            return list(map(ord, s))

        result = windows(lines * 2, encode, 8, 12, 5)
        self.assertEqual(result.shape, (8, 12))
        self.assertEqual(result.tolist(), windows(lines * 2, encode, 8, 12, 5).tolist())
        with self.assertRaises(ValueError):
            windows(lines * 2, encode, 39, 12, 5)

    def test_routed_archive(self):
        folder = base.parent / "qwen30b-routed"
        profile = json.loads((folder / "calibration.json").read_bytes())
        audit = json.loads((folder / "audit.json").read_bytes())
        self.assertEqual(audit["hashes"]["probe.npz"], profile["profile_sha256"])
        self.assertEqual(audit["linear_matrices"], 18673)
        self.assertEqual(len(audit["layers"]), 48)
        result = report()
        self.assertEqual(result["held_out"]["bf16"]["kl"], 0)
        self.assertEqual(
            result["held_out"]["bf16"]["tokens"] * 2, profile["held_out_tokens"]
        )
        self.assertEqual(result["original"]["routed"]["tokens"], 1454)
