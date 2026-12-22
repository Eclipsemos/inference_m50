"""Short-context kernels must preserve ports other than position and state size."""

import unittest
import numpy as np

from conversion.block import Step
from conversion.graph import _layout, Program, plan
from conversion.qwen35_kernels import recurrent
from conversion.qwen35_history import history, upgrade
from conversion.xh2_link import link
from conversion.xh2_scalar import Kernel, tensor
from conversion.qwen35_kernels import parallel


class HistoryTests(unittest.TestCase):
    def test_fused_multiply_add(self):
        from inference.xh2_isa import decode

        c = Kernel([tensor("x", (4,))], [tensor("y", (4,))])
        for d, a, b in ((0, 0, 0), (31, 13, 23), (8, 24, 20)):
            c.fma(d, a, b)
            word = c.words[-1]
            self.assertEqual(word & 127, 0x43)
            self.assertEqual([(word >> s) & 31 for s in (7, 15, 20, 27)], [d, a, b, d])
            self.assertEqual(decode(word).op, "fp_raw")
            for bad in (word | 1 << 25, word ^ 1 << 12):
                with self.assertRaises(ValueError):
                    decode(bad)
        for r in (-1, 32, True):
            with self.assertRaises(ValueError):
                c.fma(1, 2, r)

    def test_batched_history(self):
        from conversion.xh2_link import _section

        with self.assertRaises(ValueError):
            history(64, shared=True, columns=True, batched=True)
        for cap in (1, 7, 15, 16, 17, 64, 256):
            opts = dict(shared=True, columns=True, fused=True)
            old = history(cap, **opts)
            data = history(cap, batched=True, **opts)
            wide = history(cap, batched=True, wide=True, **opts)
            self.assertEqual(_layout(data), _layout(wide))
            self.assertTrue(link([wide, wide]))
            self.assertEqual(
                np.count_nonzero((_section(wide)[1] & 127) == 0x43),
                16 + 32 + 64 + 24 + 16,
            )
            with self.assertRaises(ValueError):
                history(cap, wide=True, **opts)
            self.assertEqual(_layout(old), _layout(data))
            self.assertNotEqual(old, data)
            self.assertTrue(link([data, data]))
            words = _section(data)[1]
            self.assertEqual(np.count_nonzero((words & 127) == 0x43), 16 + 32 + 64 + 16)
            self.assertFalse(np.any((_section(old)[1] & 127) == 0x43))

    def test_half_history(self):
        from conversion.verify_history import unpack_history

        opts = dict(shared=True, columns=True, fused=True, batched=True)
        with self.assertRaises(ValueError):
            history(64, half=True, **opts)
        for cap in (1, 17, 256):
            original = _layout(history(cap, wide=True, **opts))
            data = history(cap, wide=True, half=True, **opts)
            inputs, outputs = _layout(data)
            self.assertEqual(inputs, original[0])
            self.assertEqual(outputs[0], original[1][0])
            name, info = outputs[1]
            self.assertEqual(name, "delta_state")
            self.assertEqual(info.shape, (16, cap, 272))
            self.assertEqual(info.dtype, np.int16)
            self.assertEqual(info.size, 16 * cap * 544)
            self.assertTrue(link([data, data]))
        bits = np.zeros((16, 3, 272), np.int16)
        bits[0, 1, 127:129] = np.array([-0.25, 0.125], "f2").view("i2")
        bits[0, 1, 256:258] = np.array([0.9876543], "f").view("i2")
        row = unpack_history(bits)[0, 1]
        np.testing.assert_array_equal(
            row[[127, 128, 256]], np.array([-0.25, 0.125, 0.9876543], "f")
        )
        with self.assertRaises(ValueError):
            unpack_history(bits.astype("f"))

    def test_kernel(self):
        inputs, outputs = _layout(recurrent(unroll=8, block=4))
        for cap in (1, 31, 256):
            data = history(cap)
            old = history(cap, paired=False)
            shared = history(cap, shared=True)
            self.assertEqual(_layout(shared), _layout(data))
            cols = history(cap, shared=True, columns=True)
            self.assertEqual(_layout(cols), _layout(data))
            self.assertTrue(link([cols, cols]))
            fused = history(cap, shared=True, columns=True, fused=True)
            self.assertEqual(_layout(fused), _layout(cols))
            self.assertTrue(link([fused, fused]))
            self.assertNotEqual(fused, cols)
            self.assertNotEqual(cols, shared)
            self.assertNotEqual(shared, data)
            self.assertTrue(link([shared, shared]))
            self.assertNotEqual(old, data)
            self.assertEqual(_layout(old), _layout(data))
            args, results = _layout(data)
            self.assertEqual(args[:-1], inputs)
            self.assertEqual(args[-1][0], "position")
            self.assertEqual(args[-1][1].dtype, np.int32)
            self.assertEqual(results[0], outputs[0])
            self.assertEqual(results[1][0], "delta_state")
            self.assertEqual(results[1][1].shape, (16, cap, 264))
            self.assertTrue(link([data, data]))
        with self.assertRaises(ValueError):
            history(32, paired=False, shared=True)
        with self.assertRaises(ValueError):
            history(32, columns=True)
        with self.assertRaises(ValueError):
            history(32, shared=True, fused=True)
        for cap in (True, 0, -1, 257, 4.0):
            with self.assertRaises(ValueError):
                history(cap)

    def test_upgrade(self):
        delta = recurrent(unroll=8, block=4)
        pos = tensor("position", (1,), "int32")
        steps = [
            Step(parallel(Kernel([pos], [pos]), "dummy"), ("position",), ("unused",))
        ]
        steps.extend(
            Step(delta, ("q", "k", "v", "decay", "beta"), (f"y{i}", f"s{i}"))
            for i in range(18)
        )
        outputs = ("y17",)
        p = Program(steps, {}, outputs, plan(steps, {}, outputs), {})
        new = upgrade({0: p}, 32)[0]
        self.assertEqual(new.plan["cache_bytes"], 18 * 16 * 32 * 264 * 4)
        self.assertEqual(new.plan["allocation"], p.plan["allocation"])
        self.assertEqual(new.steps[-1].inputs[-1], "position")
        self.assertEqual(p.steps[-1].data, delta)
        with self.assertRaises(ValueError):
            upgrade({0: new}, 32)
