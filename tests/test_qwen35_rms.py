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

    def test_residual_sums(self):
        from conversion.qwen35_rms import fuse_residuals
        from conversion.qwen35_wide import tile
        from conversion.qwen35_layout import product
        from conversion.qwen35_prefill import expand

        for count in (2, 4):
            parts = tuple(f"p.te{i}" for i in range(count))
            out = ("skip", "sums")
            steps = [
                Step(
                    tile(1024, count, residual=True), parts + ("residual",), ("skip",)
                ),
                Step(partial(), ("skip",), ("sums",)),
            ]
            p = Program(steps, {}, out, plan(steps, {}, out), {})
            fused = fuse_residuals({0: p})[0]
            self.assertEqual(len(fused.steps), 1)
            step = fused.steps[0]
            self.assertEqual(step.inputs, steps[0].inputs)
            self.assertEqual(step.outputs, out)
            self.assertEqual(
                _layout(step.data)[1], _layout(steps[0].data)[1] + _layout(partial())[1]
            )
            self.assertTrue(link([step.data, scale()]))
            self.assertIs(fuse_residuals({0: fused})[0], fused)
            products = [
                Step(product(1024), ("a", f"b{i}"), (name,))
                for i, name in enumerate(parts)
            ]
            for chunk in (4, 8, 16):
                seq = expand([*products, step], chunk)
                for _ in products:
                    next(seq)
                for row in range(chunk):
                    self.assertEqual(
                        next(seq)[2],
                        tile(
                            1024, count, residual=True, sums=True, chunk=chunk, row=row
                        ),
                    )
            other = replace(steps[-1], inputs=("other",))
            unchanged = replace(p, steps=[steps[0], other])
            self.assertIs(fuse_residuals({0: unchanged})[0], unchanged)
        for n, count, residual in [(2048, 2, True), (1024, 2, False), (1024, 1, True)]:
            with self.assertRaises(ValueError):
                tile(n, count, residual=residual, sums=True)

    def test_final_residual(self):
        from conversion.qwen35_rms import fuse_residuals, fuse_packing
        from conversion.qwen35_wide import tile
        from conversion.qwen35_te import pack

        parts = tuple(f"p.te{i}" for i in range(4))
        steps = [
            Step(tile(1024, 4, residual=True), (*parts, "skip"), ("last",)),
            Step(
                rms((1, 1024), paired=True, wide=True), ("last", "weight"), ("final",)
            ),
            Step(
                pack(1024, 0, chunk=1, sparse_write=True, wide=True),
                ("final",),
                ("logits.a0",),
            ),
        ]
        out = ("logits.a0",)
        p = {0: Program(steps, {}, out, plan(steps, {}, out), {})}
        self.assertIs(fuse_residuals(p), p)
        new = fuse_residuals(p, final=True)
        self.assertEqual(len(new[0].steps), 3)
        self.assertEqual(new[0].steps[0].outputs, ("last", "final.rms_sum"))
        self.assertEqual(
            new[0].steps[1],
            Step(scale(), ("last", "weight", "final.rms_sum"), ("final",)),
        )
        self.assertIs(fuse_packing(new), new)
        self.assertIs(fuse_residuals(new, final=True), new)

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
