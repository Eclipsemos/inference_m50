import unittest
from pathlib import Path
import json
import numpy as np

from conversion.quant_linear import build_linear
from conversion.te_integer import planes, factors


class Packed(unittest.TestCase):
    def test_sign(self):
        for bits in (4, 8):
            top = 1 << (bits - 1)
            x = np.arange(-top, top, dtype=np.int8)
            np.testing.assert_array_equal(
                factors(bits) @ np.stack(planes(x, bits)).astype(np.int32), x
            )
        with self.assertRaises(ValueError):
            planes(np.array([8], np.int8), 4)
        with self.assertRaises(ValueError):
            build_linear(1, 32, 31, threaded=True)

    def test_board(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines/m74"
        for name, count in (("sathex", 8), ("planes", 2)):
            rows = [
                json.loads(s)
                for s in (root / (name + ".jsonl")).read_text().splitlines()
            ]
            self.assertEqual([r["device"] for r in rows], [0, 1])
            for r in rows:
                self.assertEqual(r["free_before"], r["free_after"])
                self.assertEqual(len(r["results"]), count)
                self.assertEqual({x["bits"] for x in r["results"]}, {4, 8})
                for x, y in zip(r["results"], rows[0]["results"], strict=True):
                    self.assertEqual(x["output"], y["output"])
                    if x.get("integer", True):
                        self.assertEqual(x["peak"], 0)
                    else:
                        self.assertLess(x["peak"], 0.0003)
