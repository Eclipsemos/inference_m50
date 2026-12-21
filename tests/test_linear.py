import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from conversion.quant_linear import Weights, build_linear, pack


class Linear(unittest.TestCase):
    def test_nibbles(self):
        vals = np.array([[-8], [7], [-1], [0], [3]], np.int8)
        p = pack(vals, 4, 3)
        self.assertEqual(p.tobytes(), bytes([0x78, 15, 0x30, 0]))
        np.testing.assert_array_equal(
            Weights(p, np.ones((1, 2)), 5, 4, 3).dequantize(), vals
        )

    def test_quantize(self):
        for bits in (4, 8):
            for g in (1, 3, 32, 64):
                w = np.random.default_rng(55).normal(size=(37, 5)).astype(np.float32)
                w[:, 0] = 0
                q = Weights.quantize(w, bits, g)
                bound = q.scales.repeat(g, axis=1)[:, :37].T * 0.501
                self.assertTrue((np.abs(q.dequantize() - w) <= bound).all())

    def test_rejections(self):
        for args in (
            (0, 1, 2, 4, 2),
            (1, 1, 1, 2, 3),
            (1, 3, 2, 8, 0),
            (1, 131072, 1, 8, 64),
        ):
            with self.assertRaises(ValueError):
                build_linear(*args, integer=True)
        with self.assertRaises(ValueError):
            pack(np.array([[8]]), 4, 32)

    def test_board(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m55/sathex.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for row in rows:
            self.assertEqual(row["free_before"], row["free_after"])
            self.assertEqual(len(row["results"]), 16)
            cases = iter(row["results"])
            for bits in (4, 8):
                for m, k, n, g in [
                    (1, 1, 1, 1),
                    (3, 37, 13, 7),
                    (4, 128, 32, 32),
                    (2, 257, 17, 64),
                ]:
                    for integer in (True, False):
                        actual = next(cases)
                        blob = build_linear(m, k, n, bits, g, integer=integer)
                        self.assertEqual(
                            actual["hmm"], hashlib.sha256(blob).hexdigest()
                        )
                        self.assertLessEqual(
                            actual["max_error"]["y"], 0 if integer else 3e-5
                        )
