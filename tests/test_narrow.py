"""Verify row-specialized schedules against native layouts and card digests."""

import json
from pathlib import Path
import unittest

from conversion.build_te import build_shape
from conversion.graph import _layout
from conversion.verify_te import digest
from inference.xh2_te import program


class Narrow(unittest.TestCase):
    def test_bounds(self):
        for shape in ((2, 2048, 2048), (128, 32, 32), (4, 2049, 1024), (True, 32, 32)):
            with self.assertRaises(ValueError):
                build_shape(*shape, narrow=True)

    def test_dispatch(self):
        for m in (1, 4, 8, 16, 32, 64):
            changed = 0
            for hart in range(32):
                for old, new in zip(program(hart), program(hart, rows=m), strict=True):
                    if old != new:
                        self.assertEqual(old[0], 8)
                        self.assertEqual(new[:4] + new[5:], old[:4] + old[5:])
                        self.assertEqual(new[4], 0x100000202F00000 + m - 1)
                        changed += 1
            self.assertEqual(changed, 128)

    def test_devices(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m64/sathex.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(len(r["results"]), 9)
            for result, ref in zip(r["results"], rows[0]["results"], strict=True):
                shape = result["shape"]
                self.assertEqual(shape, ref["shape"])
                blob = build_shape(*shape, narrow=True)
                self.assertEqual(_layout(blob), _layout(build_shape(*shape)))
                self.assertEqual(digest(blob), result["kernel"])
                self.assertEqual(result["output"], ref["output"])
                self.assertEqual(result["rounds"], 31)
                self.assertGreater(result["narrow_ns"], 0)
