"""Keep all consumers and padded row addressing when fusing hidden norms."""

import unittest

from conversion.block import Step
from conversion.graph import Program, plan, _layout
from conversion.qwen35_rms import scale, scale_pack, fuse_packing
from conversion.qwen35_te import pack
from conversion.qwen35_prefill import expand
from conversion.xh2_link import link, _section


def program(*, wide=True, export=False, second=False):
    data = pack(1024, 0, chunk=1, sparse_write=True, wide=wide)
    steps = [
        Step(scale(), ("x", "w", "sums"), ("norm",)),
        Step(data, ("norm",), ("qkv.a0",)),
    ]
    outputs = ("qkv.a0",)
    if second:
        steps.append(Step(data, ("norm",), ("gate.a0",)))
        outputs += ("gate.a0",)
    if export:
        outputs += ("norm",)
    return {
        0: Program(
            steps, {}, outputs, plan(steps, {}, outputs, separate_tiles=True), {}
        )
    }


class ScalePackTests(unittest.TestCase):
    def test_fusion(self):
        original = program()
        fused = fuse_packing(original)
        self.assertEqual(len(original[0].steps), 2)
        self.assertEqual(
            fused[0].steps, [Step(scale_pack(), ("x", "w", "sums"), ("qkv.a0",))]
        )
        self.assertEqual(_layout(scale_pack())[0], _layout(scale())[0])
        self.assertEqual(
            _layout(scale_pack())[1], _layout(original[0].steps[1].data)[1]
        )
        self.assertEqual(_section(scale_pack())[0]["workspace"]["size"], 4224)
        self.assertIs(fuse_packing(fused), fused)
        self.assertTrue(link([scale_pack(), scale_pack()]))

    def test_no_fusion(self):
        for p in (program(export=True), program(second=True), program(wide=False)):
            self.assertIs(fuse_packing(p), p)

    def test_rows(self):
        p = fuse_packing(program())[0]
        for chunk in (4, 8, 16):
            rows = expand(p.steps, chunk)
            for i in range(chunk):
                step, row, data = next(rows)
                self.assertEqual(step, p.steps[0])
                self.assertEqual(row, i)
                self.assertEqual(data, scale_pack(chunk=chunk, row=i))
                self.assertEqual(
                    _layout(data)[1],
                    _layout(
                        pack(1024, 0, chunk=chunk, row=i, wide=True, sparse_write=True)
                    )[1],
                )
        for row in (-1, 4, True):
            with self.assertRaises(ValueError):
                scale_pack(chunk=4, row=row)
