import json
from pathlib import Path
import unittest

import numpy as np
from conversion.build_te import build_shape
from conversion.graph import _layout
from conversion.prepack_te import direct_weight
from inference.xh2_te import program


class DirectTests(unittest.TestCase):
    def test_mapping(self):
        w = np.random.default_rng(102).integers(
            -128, 128, (2, 4, 8, 1024, 64), dtype=np.int8
        )
        for n in (512, 1024, 1025, 2048):
            b = direct_weight(w, n)
            for core in range(len(b)):
                for k in (0, 65, 1023, 2047):
                    for j in (0, 63, 123, 255, 256, n - 1 if n <= 1024 else 1023):
                        self.assertEqual(
                            b[core, j // 64 % 4, k, j // 256, j % 64],
                            w[core, k // 64 % 4, k // 256, j, k % 64],
                        )
        with self.assertRaises(ValueError):
            direct_weight(w[0], 512)

    def test_commands(self):
        opts = dict(prepacked=True, trim_rows=True, local_rows=True)
        for n in (1, 256, 257, 512, 1024, 1025, 1536, 2048):
            ins, _ = _layout(build_shape(4, 2048, n, narrow=True, direct=True, **opts))
            for h in range(0, 32, 4):
                cmds = list(program(h, rows=4, direct_cols=n, **opts))
                self.assertNotIn(32, [cmd[0] for cmd in cmds])
                (b,) = [cmd for cmd in cmds if cmd[0] == 4 and cmd[4].index == 1]
                self.assertEqual(b[2], 0xC0000000)
                self.assertLessEqual(64 * b[4].addend + 524288, ins[1][1].size)
                width = n if n <= 1024 else (1024 if h < 16 else n - 1024)
                self.assertEqual(
                    sum(c[0] == 8 for c in cmds), 4 * ((width + 255) // 256)
                )
        with self.assertRaises(ValueError):
            build_shape(4, 2048, 512, narrow=True, direct=True)

    def test_board(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        rows = [
            json.loads(x) for x in (root / "m102/sathex.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(len(r["results"]), 15)
        for a, b in zip(*(r["results"] for r in rows), strict=True):
            self.assertEqual(a["outputs"], b["outputs"])
            self.assertEqual(len(a["median_ns"]), 5)
            self.assertEqual(
                a["weight_bytes"], 2097152 * ((a["shape"][-1] + 1023) // 1024)
            )
