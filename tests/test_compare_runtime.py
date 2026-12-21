"""Offline replay of the recorded M4.8 runs and comparison failure checks."""

import json
from pathlib import Path
import unittest

from inference.compare_runtime import summarize


def load(name):
    path = Path(__file__).resolve().parents[1] / "conversion" / "baselines" / "m48"
    return json.loads((path / (name + ".json")).read_text(encoding="utf-8"))


class RuntimeComparison(unittest.TestCase):
    def test_replay(self):
        for model, count, stress in [("small", 4, 24), ("intel-repeat", 2, 20)]:
            saved = load(model)
            runs = saved["runs"]
            self.assertEqual(len(runs), count)
            self.assertEqual(saved["summary"], summarize(runs))
            for run in runs:
                self.assertEqual(run["before"], run["after"])
                self.assertEqual(len(run["rows"]), 10)
                self.assertEqual(len(run["stress"]), stress)
                for i, r in enumerate(run["stress"]):
                    self.assertEqual(r["cached"], r["prompt"] if i % 2 else 0)
                    self.assertEqual(r["tokens"], 16)
                for row in run["rows"]:
                    self.assertGreater(row["tps"], 0)
                    self.assertGreater(row["ttft_ms"], 0)
                    self.assertEqual(row["tokens"], 64)
                    self.assertEqual(row["cached"], 0)

    def test_intel_repeat_tokens(self):
        first = load("intel-first")["runs"]
        second = load("intel-repeat")["runs"]
        # Retain the run with concurrent Service warm-up separately.
        self.assertNotEqual(first[1]["before"], first[1]["after"])
        for key in ("model", "cpu", "device", "numpy", "python"):
            self.assertEqual(len({str(run[key]) for run in first + second}), 1)
        summarize(first + second)

    def test_mismatch(self):
        for group, key in (("rows", "sha256"), ("stress", "cached")):
            runs = load("small")["runs"]
            runs[1][group][0][key] = None
            with self.assertRaisesRegex(ValueError, "mismatch"):
                summarize(runs)

    def test_missing_backend(self):
        with self.assertRaisesRegex(ValueError, "Missing comparison"):
            summarize(load("small")["runs"][:1])
