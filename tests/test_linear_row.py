"""External weight layouts for the synthetic dual-core single-row projections."""

import json
from pathlib import Path
import unittest
import numpy as np

from conversion.build_linear_row import N, LARGE, sample, pack
from conversion.verify_linear_row import compare


class RowTests(unittest.TestCase):
    def test_physical_layout(self):
        for bits, cols in [(8, N), (16, N), (8, LARGE)]:
            w, s = sample(bits, cols)
            segments = pack(w, s)
            n = cols // 2
            width = 256 // bits
            self.assertEqual(segments[1], bytes(n * 2))
            for core in range(2):
                data = np.frombuffer(segments[core * 3], w.dtype)
                exp = np.frombuffer(segments[2 + core * 2], f"<u{bits // 8}")
                self.assertEqual(data.size, n * 1024)
                self.assertEqual(exp.size, n * 16)
                for j in (0, 1, width - 1, width, 4 * width, n - 1):
                    block, lane = divmod(j, width)
                    for g in (0, 1, 15):
                        base = (block * 16 + g) * 64 * width + lane
                        np.testing.assert_array_equal(
                            data[base : base + 64 * width : width],
                            w[g, :, core * n + j],
                        )
                        idx = (
                            ((block % 4) * (n // width // 4) + block // 4) * 16 + g
                        ) * width + lane
                        self.assertEqual(exp[idx], int(s[g, 0, core * n + j]) + 127)

    def test_nibbles(self):
        w, s = sample(4, N)
        a = pack(w, s, bits=4)
        b = pack(w, s, bits=8)
        for i in (0, 3):
            x = np.frombuffer(a[i], dtype="i1")
            expanded = np.stack(((x << 4) >> 4, x >> 4), axis=1)
            self.assertEqual(expanded.tobytes(), b[i])
        for i in (1, 2, 4):
            self.assertEqual(a[i], b[i])
        for value in (-9, 8):
            w[0, 0, 0] = value
            with self.assertRaises(ValueError):
                pack(w, s, bits=4)

    def test_invalid(self):
        for args in [(5, N), (16, LARGE), (8, 512)]:
            with self.assertRaises(ValueError):
                sample(*args)
        for bits in (8, 16):
            w, s = sample(bits)
            for a, b in [(w[:, :32], s), (w, s.astype("f")), (w, s[1:]), (w, s + 160)]:
                with self.assertRaises(ValueError):
                    pack(a, b)
            w[0, 25 if bits == 16 else 16, 0] = 1
            with self.assertRaises(ValueError):
                pack(w, s)
        for y in [np.zeros(8), np.full(8, np.nan), np.ones(7)]:
            with self.assertRaises(ValueError):
                compare(y, np.ones(8))

    def test_board_evidence(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines/m174"
        for key, n in (("small", N), ("large", LARGE)):
            doc = json.loads((root / f"{key}.jsonl").read_text())
            self.assertEqual(doc["free_before"], doc["free_after"])
            self.assertTrue(doc["guards"])
            self.assertEqual(doc["columns"], n)
            self.assertEqual(len(doc["results"]), 7)
            for r in doc["results"]:
                for label in ("w8", "project_w8"):
                    self.assertLess(r[label]["relative_l2"], 0.002)
                    if r["index"] is not None:
                        self.assertEqual(r[label]["exact_fp16"], n)
            for timing in doc["timings"]:
                for label, values in timing["execute_ns"].items():
                    self.assertEqual(len(values), 18)
                    self.assertAlmostEqual(
                        float(np.median(values[3:])) / timing["count"] / 1000,
                        timing["execute_us"][label],
                    )
