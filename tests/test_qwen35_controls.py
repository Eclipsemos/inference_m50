"""DeltaNet control tensors, chunk specialization and input validation."""

import unittest
import numpy as np
from conversion.block import Step
from conversion.graph import Program, _layout
from conversion.qwen35_controls import controls, upgrade
from conversion.qwen35_layout import product
from conversion.qwen35_prefill import expand
from conversion.qwen35_te import CHUNKS, pack
from conversion.qwen35_wide import narrow_ab
from conversion.xh2_link import link


class ControlsTests(unittest.TestCase):
    def test_chunk(self):
        part = Step(
            product(32, resident=True, strided=True, burst=True),
            ("p.qkv.a0", "p.w_ab"),
            ("p.ab.te",),
        )
        scalars = Step(
            controls(), ("p.ab.te", "p.bias", "p.rate"), ("p.decay", "p.beta")
        )
        for chunk in CHUNKS:
            stream = expand([part, scalars], chunk)
            _, row, te = next(stream)
            self.assertIsNone(row)
            for i in range(chunk):
                _, row, d = next(stream)
                self.assertEqual(i, row)
                self.assertEqual(d, controls(row=i, chunk=chunk))
                ins, outs = _layout(d)
                self.assertEqual(ins[0][1], _layout(te)[1][0][1])
                self.assertEqual([t.shape for _, t in outs], [(16,), (1, 16)])
            with self.assertRaisesRegex(ValueError, "Incomplete DeltaNet"):
                next(stream)
        self.assertTrue(link([part.data, scalars.data]))
        with self.assertRaises(ValueError):
            controls(row=4, chunk=4)

    def test_reject_incomplete(self):
        a = Step(
            pack(1024, 0, sparse_write=True, chunk=1, wide=True),
            ("p.input",),
            ("p.qkv.a0",),
        )
        ab = Step(narrow_ab(1024), ("p.input", "p.w_ab"), ("p.ab",))
        w = np.zeros((32, 1024), np.int16)
        for steps in ([ab], [a, ab], []):
            p = Program(steps, {"p.w_ab": w}, (), {}, {})
            with self.assertRaises(ValueError):
                upgrade({0: p})
            self.assertIs(p.constants["p.w_ab"], w)
