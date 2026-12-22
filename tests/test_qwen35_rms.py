"""Graph boundaries for the optional two-pass hidden normalization."""

from dataclasses import replace
import unittest

from conversion.block import Step
from conversion.graph import Program, _layout, plan
from conversion.qwen35_fused import rms
from conversion.qwen35_rms import partial, scale, upgrade
from conversion.xh2_link import link


class SplitRmsTests(unittest.TestCase):
    def test_ports(self):
        inputs, outputs = _layout(rms((1, 1024)))
        src, sums = _layout(partial())
        self.assertEqual(src, inputs[:1])
        self.assertEqual(sums[0][1].shape, (32,))
        self.assertEqual(_layout(scale()), [[*inputs, *sums], outputs])
        self.assertTrue(link([partial(), scale()]))

    def test_rewrite_preserves_head(self):
        data = rms((1, 1024))
        src = "embedding"
        steps = []
        for dst in [
            f"layers.{i}.{kind}" for i in range(24) for kind in ("input", "post")
        ] + ["final"]:
            steps.append(Step(data, (src, "weight"), (dst,)))
            src = dst
        p = Program(steps, {}, ("final",), plan(steps, {}, ("final",)), {})
        converted = upgrade({0: p})[0]
        self.assertEqual(len(converted.steps), 97)
        self.assertEqual(converted.steps[-1], steps[-1])
        self.assertEqual(converted.plan["feeds"], p.plan["feeds"])
        self.assertEqual(
            converted.steps[1].inputs, ("embedding", "weight", "layers.0.input.rms_sum")
        )
        self.assertEqual(len(p.steps), 49)
        for bad in (
            converted,
            replace(p, steps=steps[1:]),
            replace(p, steps=[replace(steps[0], data=rms((1, 2048))), *steps[1:]]),
        ):
            with self.assertRaises(ValueError):
                upgrade({0: bad})
