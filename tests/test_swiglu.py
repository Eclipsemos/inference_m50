import json
from pathlib import Path
import unittest
from conversion.graph import _layout
from conversion.qwen35_swiglu import swiglu
from conversion.xh2_scalar import Kernel


class SwigluTests(unittest.TestCase):
    def test_extents(self):
        for width, cols in [(3584, [2048, 1536] * 2), (6144, [2048] * 12)]:
            for chunk in (1, 4, 8, 16):
                ins, outs = _layout(swiglu(width, row=chunk - 1, chunk=chunk))
                self.assertEqual([t.shape[2] for _, t in ins], cols)
                self.assertTrue(all(t.size == 16384 * chunk for _, t in ins))
                self.assertEqual(outs[0][1].shape, (1, width))
        for width, row, chunk in (
            (1024, 0, 1),
            (3584, 1, 1),
            (6144, -1, 4),
            (6144, 0, 5),
        ):
            with self.assertRaises(ValueError):
                swiglu(width, row=row, chunk=chunk)
        for regs in ((10, 10), (11,), (10, 31)):
            with self.assertRaises(ValueError):
                Kernel([{}], [{}], pointers=regs)

    def test_board(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m103/sathex.jsonl"
        )
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(len(r["results"]), 8)
        for a, b in zip(*(r["results"] for r in rows), strict=True):
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(a["row"], a["chunk"] - 1)
            self.assertEqual(a["steps"], [3 if a["width"] == 3584 else 9, 1])
