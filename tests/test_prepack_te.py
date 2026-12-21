import unittest
from pathlib import Path
import json
import numpy as np
from conversion.build_te import build_shape
from conversion.g32e8 import decode
from conversion.graph import _layout
from conversion.prepack_te import pack_weight
from inference.xh2_te import program


class TestPrepack(unittest.TestCase):
    def test_layout(self):
        b = np.zeros((1, 1801, 1031), np.float16)
        b[0, 1800, 1026] = -2
        b[0, 255, 1023] = 3
        y = pack_weight(b)
        self.assertEqual(y.shape, (2, 4, 8, 1024, 64))
        self.assertEqual(y.nbytes, 4194304)
        x = decode(y)
        self.assertEqual(x[1, 0, 7, 2, 8], -2)
        self.assertEqual(x[0, 3, 0, 1023, 63], 3)
        self.assertEqual(np.count_nonzero(x), 2)
        for bad in (b[0], b.astype("f"), b[:, :, :0], np.zeros((1, 2049, 1), "f2")):
            with self.assertRaises(ValueError):
                pack_weight(bad)

    def test_schedule(self):
        with self.assertRaises(ValueError):
            build_shape(4, 2048, 2048, narrow=True, prepacked=True)
        for m in (1, 4, 8, 16, 32, 64):
            opts = dict(local_rows=True, prepacked=True)
            ins, _ = _layout(build_shape(m, 2048, 512, narrow=True, **opts))
            self.assertEqual(ins[1][1].dtype, np.int8)
            self.assertEqual(ins[1][1].size, 4194304)
            offsets = []
            for h in range(32):
                cmds = list(program(h, rows=m, **opts))
                self.assertEqual(sum(cmd[0] == 68 for cmd in cmds), int(h % 4 == 0))
                for cmd in cmds:
                    if cmd[0] == 4 and cmd[4].index == 1:
                        self.assertEqual((cmd[1] >> 36) + 1, 524288)
                        offsets.append(cmd[4].addend * 64)
            self.assertEqual(offsets, list(range(0, 4194304, 524288)))

    def test_hardware_records(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"

        def read(stage):
            return [
                json.loads(line)
                for line in (root / stage / "sathex.jsonl").read_text().splitlines()
            ]

        for g, p, q in zip(read("m92"), read("m93"), read("m91"), strict=True):
            self.assertEqual(g["cast"]["checked_bytes"], 131072)
            self.assertEqual([x["bits"] for x in g["products"]], [4, 8])
            for r in (g, p):
                self.assertEqual(r["device"], q["device"])
                self.assertEqual(r["free_after"], r["free_before"])
            for a, b in zip(p["results"], q["results"], strict=True):
                self.assertEqual(a["outputs"], b["outputs"])
                self.assertEqual(a["shape"], b["shape"])
                self.assertEqual(len(a["median_ns"]), 3)
