"""Verify the interface and memory instructions of paired Qwen kernels."""

import unittest
from conversion.graph import Program, _layout
from conversion.block import Step
from conversion.qwen35_fused import rms, qkv_norm
from conversion.qwen35_kernels import recurrent, lookup
from conversion.qwen35_pairs import upgrade
from conversion.xh2_link import _section, link
from inference.xh2_isa import decode


class PairedTests(unittest.TestCase):
    def test_known_kernels_only(self):
        shapes = [(1, 1024), (1, 2048), (16, 128), (1, 8, 256), (1, 2, 256)]
        source = [
            recurrent(unroll=8, block=4),
            *(rms(s) for s in shapes),
            lookup(256, 1024),
        ]
        p = Program([Step(data, (), ()) for data in source], {}, (), {}, {})
        new = upgrade({0: p})[0]
        self.assertIs(new.steps[-1], p.steps[-1])
        self.assertIs(new.plan, p.plan)
        for i, s in enumerate(new.steps[:-1]):
            self.assertNotEqual(s.data, source[i])
            self.assertEqual(p.steps[i].data, source[i])
            self.assertEqual(_layout(s.data), _layout(source[i]))
            self.assertEqual(s.data, upgrade({0: new})[0].steps[i].data)
            instructions = list(map(decode, map(int, _section(s.data)[1])))
            self.assertTrue(
                any(
                    x.op == "ld" and x.rs1 == (17 if i == 0 else 21)
                    for x in instructions
                )
            )
            offsets = [x.imm for x in instructions if x.op == "sd"]
            self.assertEqual(
                sorted(offsets),
                [] if i else [512 * v + d for v in range(4) for d in (0, 8)],
            )
        self.assertTrue(link([s.data for s in new.steps]))

    def test_norm_width(self):
        with self.assertRaises(ValueError):
            rms((1, 1024), wide=True)
        source = [qkv_norm(), rms((16, 128)), rms((1, 2, 256))]
        p = Program([Step(data, (), ()) for data in source], {}, (), {}, {})
        new = upgrade({0: p}, wide_norm=True)[0]
        self.assertIs(new.plan, p.plan)
        for a, b in zip(p.steps, new.steps):
            self.assertNotEqual(a.data, b.data)
            self.assertEqual(_layout(a.data), _layout(b.data))
        self.assertTrue(link([s.data for s in new.steps]))

    def test_invalid_block(self):
        with self.assertRaises(ValueError):
            recurrent(unroll=8, paired=True)
