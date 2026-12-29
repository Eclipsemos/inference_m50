"""Validation of paired SatHex load tests without board dependencies."""

import unittest
from tools.board_bench.verify_variants import summarize


class Variants(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                mode=mode,
                devices="01",
                workers=8,
                spin_ms=0,
                rate=200,
                seconds=20,
                submitted=4000,
                completed=4000,
                errors=0,
                timeouts=0,
                unsent=0,
                within_33_ms=3000,
                effective_rps=150.0,
                devices_used={"0": 2100, "1": 1900},
                p99_ms=i + 1,
            )
            for i, mode in enumerate(
                ["plain", "async", "async", "plain", "plain", "async"]
            )
        ]

    def test_median_per_mode(self):
        summary = summarize(self.rows)
        self.assertEqual(summary["async"]["p99_ms"], 3)
        self.assertEqual(summary["plain"]["p99_ms"], 4)
        self.assertEqual(summary["plain"]["completed"], 12000)

    def test_incomplete_and_unbalanced(self):
        with self.assertRaises(ValueError):
            summarize(self.rows[:-1])
        self.rows[1]["devices_used"] = {"0": 4000}
        with self.assertRaises(ValueError):
            summarize(self.rows)

    def test_inconsistent_count(self):
        self.rows[3]["unsent"] = 1
        with self.assertRaises(ValueError):
            summarize(self.rows)
