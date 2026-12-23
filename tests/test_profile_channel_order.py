"""Check the permutations and train/held-out split used by the projection survey."""

import unittest
import numpy as np

from conversion.g32e8 import LANES, decode, encode
from conversion.profile_channel_order import errors, orders


class ChannelOrderTests(unittest.TestCase):
    def test_reduced_lanes(self):
        x = np.random.default_rng(343).permutation(1024).astype("f")[None, :]
        perms = orders(x)
        base = np.arange(1024)
        for perm in perms.values():
            np.testing.assert_array_equal(np.sort(perm), base)
        np.testing.assert_array_equal(perms["base"], base)
        np.testing.assert_array_equal(x[0, perms["rank"]], base)
        reduced = np.isin(base % 64, LANES)
        np.testing.assert_array_equal(
            np.sort(x[0, perms["global"][reduced]]), base[:256]
        )
        for name, initial in (("local", base), ("sorted", perms["rank"])):
            groups = perms[name].reshape(16, 64)
            expected = initial.reshape(16, 64)
            np.testing.assert_array_equal(np.sort(groups), np.sort(expected))
            np.testing.assert_array_equal(
                np.sort(x[0, groups[:, LANES]]), np.sort(x[0, expected])[:, :16]
            )

    def test_split(self):
        from unittest.mock import patch

        rng = np.random.default_rng(57)
        x = rng.normal(size=(12, 1024)).astype("f")
        w = rng.normal(size=(4, 1024)).astype("f")
        with self.assertRaises(ValueError):
            list(errors(x, w, len(x)))
        with patch("conversion.profile_channel_order.quant") as quant:
            quant.side_effect = lambda w, x, damp: encode(w.astype("f2"))
            result = list(errors(x, w, 8))
            self.assertEqual(len(result), 10)
            self.assertEqual(quant.call_count, 10)
            for call in quant.call_args_list:
                np.testing.assert_array_equal(np.sort(call.args[1]), np.sort(x[:8]))
            d = x @ (w - decode(encode(w.astype("f2")))).T
            for name, s in (("train", slice(8)), ("test", slice(8, None))):
                self.assertAlmostEqual(
                    result[0][name],
                    np.linalg.norm(d[s]) / np.linalg.norm(x[s] @ w.T),
                    places=5,
                )
