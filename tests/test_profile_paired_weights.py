import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from conversion.g32e8 import encode, decode
from conversion.profile_paired_weights import expand_pair, copy_constants, pairs
from conversion.qwen35_paired_mlp import pack, weights


class SensitivityTest(unittest.TestCase):
    def test_unpack_and_restore(self):
        rng = np.random.default_rng(318)
        a, b = encode(rng.normal(size=(2, 2048, 16, 64)).astype("f2"))
        full = pack(a, b)
        for slabs in (1, 2):
            for x, ref in zip(expand_pair(full[:slabs]), (a, b), strict=True):
                self.assertEqual(x.shape, full[:slabs].shape)
                self.assertTrue(x.flags.c_contiguous)
                n = slabs * 1024
                w = weights(x if slabs == 2 else np.concatenate([x, x]))
                np.testing.assert_array_equal(w[:n], decode(ref[:n]).reshape(n, -1))
        for bad in (full[:0], full[0], full.view("u1")):
            with self.assertRaises(ValueError):
                expand_pair(bad)

    def test_pairs(self):
        for family, n in (("qkv", 4), ("mlp", 4), ("attn", 2), ("down", 4)):
            self.assertEqual(len(set(sum(pairs(family), ()))), n)
        with self.assertRaises(ValueError):
            pairs("invalid")

    def test_reject_wrong_layout(self):
        x = np.zeros((2, 4), "i1")
        buf = Mock(size=x.nbytes)
        model = SimpleNamespace(
            session=SimpleNamespace(
                state={"x": Mock(buffer=Mock(return_value=buf))},
                variants={0: SimpleNamespace(constants={"x": x})},
            )
        )
        for bad in (x.view("u1"), x.T, x[:, ::-1]):
            with self.assertRaises(ValueError):
                copy_constants(model, {"x": bad})
        buf.copy_from_host.assert_not_called()
        copy_constants(model, {"x": x})
        buf.copy_from_host.assert_called_once_with(x)
