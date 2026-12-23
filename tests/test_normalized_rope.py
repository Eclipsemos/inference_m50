"""Only private, matched Q and K normalizations may share rotary encoding."""

import unittest

from conversion.block import Step
from conversion.graph import Program, plan
from conversion.qwen35_fused import rms
from conversion.qwen35_kernels import partial_rope
from conversion.qwen35_rope import fuse, normalized_rope
from conversion.xh2_link import link


def program(*, export=False, same=True, wide=True):
    steps = []
    for name, heads in (("q", 8), ("k", 2)):
        phase = "phase" if same or name == "q" else "other"
        steps.extend(
            [
                Step(
                    rms((1, heads, 256), paired=True, wide=wide),
                    (name, name + "w"),
                    (name + "n",),
                ),
                Step(
                    partial_rope(heads, threaded=True, wide=True),
                    (name + "n", phase),
                    (name + "r",),
                ),
            ]
        )
    outputs = ("qr", "kr", "kn") if export else ("qr", "kr")
    return {0: Program(steps, {}, outputs, plan(steps, {}, outputs), {})}


class NormalizedRoPETests(unittest.TestCase):
    def test_private(self):
        original = program()
        p = fuse(original)[0]
        self.assertEqual(
            p.steps,
            [Step(normalized_rope(), ("q", "qw", "k", "kw", "phase"), ("qr", "kr"))],
        )
        self.assertEqual(original[0].plan["feeds"], p.plan["feeds"])
        self.assertTrue(link([normalized_rope()] * 2))
        for other in (program(export=True), program(same=False), program(wide=False)):
            self.assertIs(fuse(other), other)
