"""Compare raw first-token scores without a board or GPU runtime."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from inference.compare_logits import compare, run


class LogitChecks(unittest.TestCase):
    def test_shift(self):
        stats = compare([5, 1, 3], [1, 5, 3])
        self.assertFalse(stats["top1_match"])
        self.assertEqual(stats["reference_rank"], 3)
        self.assertEqual(stats["top3"], [1, 2, 0])
        self.assertAlmostEqual(stats["rmse"], (32 / 3) ** 0.5)
        with self.assertRaises(ValueError):
            compare([1, 2, 3], [1, float("nan"), 3])
        with self.assertRaises(ValueError):
            compare([1, 2, 3], [1, 2, 3, 4])

    def test_matching_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "reference.npz"
            other = Path(tmp) / "candidate.npz"
            np.savez(ref, ids_0=[1, 2], logits_0=[1, 2, 3])
            np.savez(other, ids_0=[2, 1], logits_0=[1, 2, 3])
            self.assertEqual(run(ref, ref, 0)[0]["rmse"], 0)
            with self.assertRaisesRegex(ValueError, "Different prompt"):
                run(ref, other, 0)
