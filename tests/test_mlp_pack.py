"""Feedforward fusion must preserve each row and keep its four output tiles separate."""

import unittest

from conversion.block import Step
from conversion.graph import Program, plan, _layout
from conversion.qwen35_layout import product
from conversion.qwen35_mlp import fuse, mlp_pack
from conversion.qwen35_prefill import expand
from conversion.qwen35_swiglu import swiglu
from conversion.qwen35_te import pack_down
from conversion.xh2_link import link


def program(*, export=False, shared=False, interleaved=True):
    parts = tuple(f"ff.te{i}" for i in range(4))
    steps = [
        Step(product(n), ("a", f"w{i}"), (parts[i],))
        for i, n in enumerate((2048, 1536) * 2)
    ]
    ff = swiglu(3584, wide=True, interleaved=interleaved)
    steps.append(Step(ff, parts, ("layer.ff",)))
    tiles = tuple(f"down.a{i * 1024}" for i in range(4))
    steps.append(Step(pack_down(), ("layer.ff",), tiles))
    if shared:
        steps.append(
            Step(pack_down(), ("layer.ff",), tuple(f"other{i}" for i in range(4)))
        )
    outputs = (*tiles, "layer.ff") if export else tiles
    return {0: Program(steps, {}, outputs, plan(steps, {}, outputs), {})}


class PackedMLPTests(unittest.TestCase):
    def test_private(self):
        p = program()
        q = fuse(p)
        self.assertIs(fuse(q), q)
        self.assertEqual(len(q[0].steps), 5)
        self.assertEqual(
            q[0].steps[-1], Step(mlp_pack(), p[0].steps[4].inputs, p[0].outputs)
        )
        self.assertEqual(
            len({q[0].plan["allocation"][k]["slot"] for k in p[0].outputs}), 4
        )
        self.assertTrue(link([mlp_pack()] * 2))
        for other in (
            program(export=True),
            program(shared=True),
            program(interleaved=False),
        ):
            self.assertIs(fuse(other), other)

    def test_prefill(self):
        q = fuse(program())[0]
        for k in (4, 8, 16):
            seq = expand(q.steps, k)
            for _ in range(4):
                self.assertIsNone(next(seq)[1])
            for i in range(k):
                opts = dict(row=i, chunk=k)
                data = mlp_pack(**opts)
                self.assertEqual(next(seq), (q.steps[-1], i, data))
                self.assertEqual(
                    _layout(data)[0],
                    _layout(swiglu(3584, wide=True, interleaved=True, **opts))[0],
                )
                self.assertEqual(_layout(data)[1], _layout(pack_down(**opts))[1])
            with self.assertRaises(ValueError):
                mlp_pack(row=k, chunk=k)
        with self.assertRaises(ValueError):
            next(expand(q.steps[-1:], 4))
