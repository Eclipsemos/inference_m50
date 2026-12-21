import unittest
import numpy as np
from conversion.g32e8 import encode, decode, activation_bytes, digits, combine


class TestG32(unittest.TestCase):
    def test_encoding(self):
        z = np.zeros(64, np.float16)
        y = encode(z)
        self.assertEqual(y[16:32:2].tolist(), [1, 1, 0, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(decode(y), z)
        y[48] ^= 1
        with self.assertRaises(ValueError):
            decode(y)
        z[0] = -128
        z[2] = 127
        z[16] = 3
        z[18] = -5
        np.testing.assert_array_equal(
            decode(encode(z))[[0, 2, 16, 18]], [-128, 128, 4, -4]
        )
        for bad in [z[:63], z.astype("f"), z + np.inf]:
            with self.assertRaises(ValueError):
                encode(bad)

    def test_layout(self):
        x = np.arange(2048, dtype="f2")[None]
        np.testing.assert_array_equal(
            activation_bytes(x)[2, 0, 64:128], encode(x[0, 384:448])
        )

    def test_exact(self):
        rng = np.random.default_rng(6)
        a = rng.integers(-128, 128, 2048, dtype=np.int8)
        for bits in (4, 8):
            limit = 1 << (bits - 1)
            b = rng.integers(-limit, limit, (2048, 17), dtype=np.int8)
            x, w = digits(a, b, bits)
            p = (x.astype("f") @ w.astype("f")).astype("f2")
            np.testing.assert_array_equal(
                combine(p, bits), a.astype("i") @ b.astype("i")
            )
        with self.assertRaises(ValueError):
            digits(a, b, 4)
        with self.assertRaises(ValueError):
            combine(p[:, :4], 8)
