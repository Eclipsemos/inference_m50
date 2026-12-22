"""M11.4 offline tile layout and command tests."""

import unittest
import numpy as np
from inference.xh2_te import program
from conversion.qwen35_layout import format_weight, product, upgrade
from conversion.qwen35_tiles import product as old_product
from conversion.graph import Program, _layout
from conversion.block import Step


class LayoutTests(unittest.TestCase):
    def test_constant_reuse(self):
        from inference.xh2_te_codegen import assemble
        from conversion.qwen35_layout import pin_operands

        with self.assertRaises(ValueError):
            assemble(2048, resident=True)
        for n in (1, 512, 1024, 1025, 2048):
            for chunk in (1, 4, 16):
                old = product(n, chunk)
                new = product(n, chunk, resident=True)
                self.assertEqual(_layout(old), _layout(new))
                self.assertLess(len(new), len(old))
            source = Program(
                [
                    Step(b, ("x", "w"), (f"layer.te{i}",))
                    for i, b in enumerate((old_product(n), product(n)))
                ],
                {},
                (),
                {},
                {},
            )
            pinned = pin_operands({0: source})[0]
            self.assertIs(pinned.steps[0], source.steps[0])
            self.assertEqual(pinned.steps[1].data, product(n, resident=True))
            self.assertIs(pinned.constants, source.constants)
            self.assertEqual(pinned.steps, pin_operands({0: pinned})[0].steps)

    def test_slices_and_widths(self):
        for n in (1, 1024, 1025, 2048):
            shape = ((n + 1023) // 1024, 4, 2048, 4, 64)
            x = np.random.default_rng(n).integers(-128, 128, shape, dtype=np.int8)
            y = format_weight(x, n).reshape(-1, 2, 4, 65536)
            self.assertFalse(np.shares_memory(x, y))
            for half in range(2):
                for group in range(4):
                    a = x.reshape(-1, 2048, 4, 64)[
                        :, half * 1024 : (half + 1) * 1024, group
                    ]
                    for k in range(0, 1024, 192):
                        b = a[:, k : k + 192]
                        actual = y[
                            :, half, group, k * 64 : (k + b.shape[1]) * 64
                        ].reshape(len(a), 2, -1, 32)
                        for lane in range(2):
                            np.testing.assert_array_equal(
                                actual[:, lane], b[:, :, 32 * lane : 32 * (lane + 1)]
                            )
            for chunk in (1, 4, 16):
                self.assertEqual(
                    _layout(product(n, chunk)), _layout(old_product(n, chunk))
                )
            with self.assertRaises(ValueError):
                format_weight(x, 2048 if n <= 1024 else 1)

    def test_routing(self):
        opts = dict(
            rows=4, local_rows=True, prepacked=True, trim_rows=True, direct_cols=2048
        )
        for h in range(32):
            cmds = list(program(h, **opts, formatted=True))
            self.assertFalse(any(c[0] == 40 for c in cmds))
            if h % 4:
                continue
            spans = []
            for c in cmds:
                if c[0] != 44 or c[1] == 0x400000000300000F:
                    continue
                start = (c[2] - 0xC0000000) >> 10
                size = 2048 if c[1] == 0x400000004201F003 else 6144
                spans.append((start, start + size))
            spans.sort()
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], 524288)
            self.assertEqual(
                [end for _, end in spans[:-1]], [start for start, _ in spans[1:]]
            )
        with self.assertRaises(ValueError):
            list(program(0, formatted=True))

    def test_shared_constant(self):
        x = np.zeros((1, 4, 2048, 4, 64), np.int8)
        steps = [Step(old_product(512), ("a", "b"), (f"x.te{i}",)) for i in range(2)]
        p = Program(steps, {"b": x}, (), {}, {})
        q = upgrade({0: p})[0]
        self.assertIs(p.constants["b"], x)
        self.assertIsNot(q.constants["b"], x)
        self.assertEqual([s.data for s in q.steps], [product(512)] * 2)
        with self.assertRaises(ValueError):
            upgrade({0: q})
