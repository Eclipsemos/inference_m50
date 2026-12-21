import json
from pathlib import Path
import unittest
from dataclasses import replace
import numpy as np
from conversion import compact_te as te
from conversion.graph import _layout


class Compact(unittest.TestCase):
    def test_layout(self):
        w = np.zeros((32, 1536), np.int16)
        w[:, 0] = 0x3F80
        w[:, 1] = -0x4080
        for bits in (4, 8):
            q = te.quantize(w, bits)
            self.assertEqual(q.packed.nbytes, 32 * 1536 * bits // 8)
            np.testing.assert_array_equal(
                te.expand_weight(q)[0].T, (w.astype(np.int32) << 16).view(np.float32)
            )
            with self.assertRaises(ValueError):
                te.expand_weight(replace(q, scales=-q.scales))
            with self.assertRaises(ValueError):
                te.expand_weight(replace(q, k=1024))
        for k in (1024, 2048, 3584, 6144):
            for start in range(0, k, 2048):
                inp, out = _layout(te.product(min(k - start, 2048), 512))
                self.assertEqual(inp[0][1], _layout(te.pack(k, start))[1][0][1])
                self.assertEqual(out[0][1], _layout(te.reduce(512, 1))[0][0][1])
        for f, args in [
            (te.pack, (2048, 2048)),
            (te.reduce, (32, 4)),
            (te.product, (512, 2048)),
            (te.quantize, (w, 5)),
        ]:
            with self.assertRaises(ValueError):
                f(*args)

    def test_devices(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m81/sathex.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(len(r["results"]), 8)
            for m in r["results"]:
                self.assertEqual(m["products"], (m["k"] + 2047) // 2048)
                self.assertEqual(
                    m["packed_bytes"], m["k"] * m["n"] * (m["bits"] + 1) // 8
                )
                self.assertLess(m["relative_error"], 0.03)
                self.assertLess(m["original_error"], 0.14 if m["bits"] == 4 else 0.03)
        self.assertEqual(
            [m["output"] for m in rows[0]["results"]],
            [m["output"] for m in rows[1]["results"]],
        )
