"""Projected convolutions only replace private, losslessly packable joins."""

import unittest

import numpy as np

from conversion.block import Step
from conversion.graph import Program, plan, _layout
from conversion.qwen35_conv import fuse, packed_weights, projected_conv, SIZES
from conversion.qwen35_layout import product
from conversion.qwen35_prefill import expand
from conversion.qwen35_wide import conv4, join
from conversion.xh2_link import link


def program(*, export=False, shared=False, exact=True):
    parts = tuple(f"qkv.te{i}" for i in range(3))
    steps = [
        Step(product(2048), ("a", f"w{i}"), (part,)) for i, part in enumerate(parts)
    ]
    steps.append(Step(join(SIZES), parts, ("qkv",)))
    conv = conv4()
    steps.append(Step(conv, ("qkv", "w"), ("y", "history")))
    if shared:
        steps.append(Step(conv, ("qkv", "w"), ("other", "history2")))
    weights = {"w": np.full((6144, 4), 1 if exact else 1.3, np.float32)}
    outputs = ("y", "qkv") if export else ("y",)
    return {0: Program(steps, weights, outputs, plan(steps, weights, outputs), {})}


class ProjectedConvTests(unittest.TestCase):
    def test_bits(self):
        raw = np.arange(6144 * 4, dtype=np.uint32).reshape(6144, 4)
        raw[0] = [0x8000, 0x0001, 0x7F7F, 0xFF7F]
        x = (raw << 16).view("f")
        packed = packed_weights(x)
        self.assertEqual(packed.dtype, np.int16)
        self.assertEqual(packed.shape, (1536, 4, 4))
        self.assertTrue(packed.flags.c_contiguous)
        np.testing.assert_array_equal(
            packed.view("u2").swapaxes(1, 2).reshape(raw.shape), raw
        )
        for invalid in [x[:4], x.astype("d"), np.full_like(x, 0.1)]:
            with self.assertRaises(ValueError):
                packed_weights(invalid)

    def test_fusion(self):
        p = program()
        new = fuse(p)
        self.assertIs(fuse(new), new)
        self.assertEqual(len(new[0].steps), 4)
        self.assertEqual(
            new[0].steps[-1],
            Step(projected_conv(), (*p[0].steps[3].inputs, "w"), ("y", "history")),
        )
        self.assertEqual(p[0].constants["w"].dtype, np.float32)
        self.assertEqual(new[0].plan["constant_bytes"], 6144 * 4 * 2)
        self.assertEqual(_layout(projected_conv())[1], _layout(conv4())[1])
        self.assertTrue(link([projected_conv()] * 2))
        for other in (program(export=True), program(shared=True), program(exact=False)):
            self.assertIs(fuse(other), other)

    def test_prefill(self):
        p = fuse(program())[0]
        for k in (4, 8, 16):
            seq = expand(p.steps, k)
            for _ in range(3):
                self.assertIsNone(next(seq)[1])
            for row in range(k):
                opts = dict(row=row, chunk=k)
                data = projected_conv(**opts)
                self.assertEqual(next(seq), (p.steps[-1], row, data))
                self.assertEqual(_layout(data)[0][:3], _layout(join(SIZES, **opts))[0])
        for row in (True, 4, -1):
            with self.assertRaises(ValueError):
                projected_conv(chunk=4, row=row)
