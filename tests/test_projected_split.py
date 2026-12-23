"""The fused Q/gate reduction must retain both outputs for each prefill row."""

import unittest

from conversion.block import Step
from conversion.graph import Program, plan, _layout
from conversion.qwen35_kernels import split_gate
from conversion.qwen35_layout import product
from conversion.qwen35_prefill import expand
from conversion.qwen35_wide import fuse_split, split_join, join
from conversion.xh2_link import link


def program(*, export=False, shared=False, repeat=False):
    parts = ("q.te0", "q.te1")
    steps = [
        Step(product(2048), ("a", f"w{i}"), (part,)) for i, part in enumerate(parts)
    ]
    steps.append(
        Step(join((2048, 2048)), parts[:1] * 2 if repeat else parts, ("pair",))
    )
    split = split_gate(threaded=True, wide=True)
    steps.append(Step(split, ("pair",), ("q", "gate")))
    if shared:
        steps.append(Step(split, ("pair",), ("q2", "gate2")))
    outputs = ("q", "gate", "pair") if export else ("q", "gate")
    return {0: Program(steps, {}, outputs, plan(steps, {}, outputs), {})}


class ProjectedSplitTests(unittest.TestCase):
    def test_private_only(self):
        original = program()
        p = fuse_split(original)[0]
        self.assertEqual(len(p.steps), 3)
        self.assertEqual(p.steps[-1], Step(split_join(), ("q.te0", "q.te1"), p.outputs))
        self.assertEqual(
            _layout(split_join())[1], _layout(original[0].steps[-1].data)[1]
        )
        self.assertTrue(link([split_join()] * 2))
        for other in (program(export=True), program(shared=True), program(repeat=True)):
            self.assertIs(fuse_split(other), other)

    def test_prefill(self):
        steps = fuse_split(program())[0].steps
        for k in (4, 8, 16):
            seq = expand(steps, k)
            for _ in range(2):
                self.assertIsNone(next(seq)[1])
            for row in range(k):
                opts = dict(row=row, chunk=k)
                data = split_join(**opts)
                self.assertEqual(next(seq), (steps[-1], row, data))
                self.assertEqual(
                    _layout(data)[0], _layout(join((2048, 2048), **opts))[0]
                )
        for row in (True, 4, -1):
            with self.assertRaises(ValueError):
                split_join(chunk=4, row=row)
        with self.assertRaisesRegex(ValueError, "two Q/gate"):
            next(expand(steps[2:], 4))
