"""Check GPTQ damping in each paired 0.8B projection converter."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from conversion import qwen35_combined, qwen35_paired_mlp, qwen35_paired_qkv


class PairedDampingTest(unittest.TestCase):
    def test_damping_reaches_every_matrix_in_a_pair(self):
        w = np.zeros((2048, 1024), "f")
        slab = np.zeros((1, 4, 2048, 4, 64), "b")
        for module, slices, keys, count in (
            (qwen35_paired_mlp, 24, ("ff_gate.b0_0", "up.b0_0"), 1),
            (qwen35_paired_qkv, 18, ("qkv.b0_0", "qkv.b2048_0"), 1),
            (qwen35_combined, 144, ("attn.b0_0", "attn.b0_1024"), 2),
        ):
            p = SimpleNamespace(constants={"layers.0." + key: slab for key in keys})
            x = np.ones((1, slices, 1024), "f")
            for kwargs, expected in (({}, 0.15), ({"damp": 1.0}, 1.0)):
                with (
                    self.subTest(module=module.__name__, expected=expected),
                    patch.object(module, "weights", return_value=w),
                    patch.object(
                        module, "quant", return_value=np.zeros((4096, 16, 64), "b")
                    ) as quant,
                    patch.object(module, "pack", return_value=slab),
                ):
                    key, _ = next(module.prepare(p, x, **kwargs))
                    self.assertEqual(key, "layers.0." + keys[0])
                    self.assertEqual(
                        [call.kwargs["damp"] for call in quant.call_args_list],
                        [expected] * count,
                    )

    def test_invalid_damping(self):
        x = np.ones((1, 1024), "f")
        for bad in (0, -1, 1.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                qwen35_paired_mlp.quant(x, x, damp=bad)
