"""Reconcile actual board transfers, cycle labels and HTTP intervals."""

import json
from pathlib import Path
import unittest

from conversion.decode_budget import budget


class DecodeBudgetTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        self.weights, self.trace, self.stream = [
            json.loads((root / (item + ".jsonl")).read_text(encoding="utf8"))
            for item in ("m384/weights", "m378/linear", "m377/stream")
        ]

    def result(self):
        return budget(self.weights, self.trace, self.stream)

    def test_matched_runs(self):
        d = self.result()
        self.assertEqual(d["trace_steps"], 30)
        self.assertEqual(d["requested_mib"], 1252)
        self.assertEqual(d["groups"]["ff_gate"]["products"], 96)
        self.assertEqual(d["groups"]["head"]["requested_mib"], 262)
        self.assertAlmostEqual(d["gap_ms"], 12.735, places=3)
        self.assertAlmostEqual(d["required_fraction_saved"], 0.41488, places=5)
        self.assertAlmostEqual(
            d["projected_tps_if_tower_and_head_time_halved"], 45.669, places=3
        )
        self.assertEqual(self.weights["free_before"], self.weights["free_after"])

    def test_inconsistent_groups(self):
        a, b = self.weights["compiled"]["groups"][:2]
        a["products"] += 1
        b["products"] -= 1
        with self.assertRaises(ValueError):
            self.result()

    def test_mismatched_settings(self):
        for obj, key, value in (
            (self.trace, "program_sha256", "other"),
            (self.weights, "trim_mlp", False),
            (self.stream["compiled_options"], "ring_conv", False),
            (self.stream["trials"][0]["samples"][0], "ids", [5]),
            (self.stream["trials"][0]["samples"][0], "last", float("nan")),
            (self.trace["original"], "ids", []),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                with self.assertRaises(ValueError):
                    self.result()
                obj[key] = old
