import json
from pathlib import Path
import unittest

from conversion.build_te import build_shape
from conversion.graph import _layout
from inference.xh2_te import program

ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines"


class TrimTests(unittest.TestCase):
    def test_extents(self):
        for m in (1, 4, 8, 16, 32, 64):
            rows = max(4, m)
            opts = dict(local_rows=True, trim_rows=True)
            ins, outs = _layout(build_shape(m, 1024, 512, narrow=True, **opts))
            self.assertEqual(
                [info.size for _, info in ins + outs],
                [4096 * rows, 8388608, 4096 * rows],
            )
            for h in range(0, 32, 4):
                (store,) = [c for c in program(h, rows=m, **opts) if c[0] == 0]
                self.assertEqual((store[1] >> 24) & 2047, rows - 1)
                self.assertEqual((store[3] >> 12) & 2047, rows - 1)
                self.assertEqual(store[4].index, 2)
        for opts in ({}, {"local_rows": True}, {"narrow": True}):
            with self.assertRaises(ValueError):
                build_shape(4, 2048, 2048, trim_rows=True, **opts)

    def test_board(self):
        def read(stage):
            return [
                json.loads(x)
                for x in (ROOT / stage / "sathex.jsonl").read_text().splitlines()
            ]

        rows = read("m101")
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r, old in zip(rows, read("m93"), strict=True):
            self.assertEqual(r["free_before"], r["free_after"])
            for a, b in zip(r["results"], old["results"], strict=True):
                self.assertEqual(a["shape"], b["shape"])
                self.assertEqual(a["outputs"], b["outputs"])
                self.assertEqual(a["row_bytes"], [4096 * max(4, a["shape"][0])] * 2)
                self.assertEqual(len(a["median_ns"]), 4)
