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
