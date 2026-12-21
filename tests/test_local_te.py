from pathlib import Path
import json
import unittest
from inference.xh2_te import program, Address
from conversion.build_te import build_shape
from conversion.graph import _layout


class LocalRows(unittest.TestCase):
    def test_local(self):
        for m in (1, 4, 8, 16, 32, 64):
            self.assertEqual(
                _layout(build_shape(m, 2048, 2048, narrow=True)),
                _layout(build_shape(m, 2048, 2048, narrow=True, local_rows=True)),
            )
            for h in range(32):
                cmds = list(program(h, rows=m, local_rows=True))
                self.assertFalse(
                    any(
                        isinstance(v, Address) and v.index == 3
                        for cmd in cmds
                        for v in cmd
                    )
                )
                aa = [cmd for cmd in cmds if cmd[0] == 4 and cmd[4].index == 0]
                self.assertEqual(len(aa), int(h in (0, 16)))
                if aa:
                    self.assertEqual(aa[0][4].addend, 0)
                    self.assertEqual((aa[0][1] >> 36) + 1, max(m, 4) * 4096)
        with self.assertRaises(ValueError):
            build_shape(2048, 2048, 2048, local_rows=True)

    def test_measurements(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m91/sathex.jsonl"
        )
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(len(r["results"]), 9)
        for x, y in zip(*[r["results"] for r in rows], strict=True):
            self.assertEqual(x["shape"], y["shape"])
            self.assertEqual(x["outputs"], y["outputs"])
            self.assertEqual(x["rounds"], 21)
            self.assertEqual(len(x["median_ns"]), 2)
