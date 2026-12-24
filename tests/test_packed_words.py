import unittest
import numpy as np

from conversion.verify_packed_words import audit, copies, differences


def tiles():
    x = np.zeros((4, 1, 4, 2048), np.float16)
    x[:, 0, :2] = np.arange(4, dtype=np.float16)[:, None, None] + 1
    return x


def check(a, b):
    return audit(
        dict(
            times=[[1], [1]],
            guards=True,
            differences=[[0, *row] for row in differences(a, b)],
            copies=[[0, i, *row] for i, t in enumerate((a, b)) for row in copies(t)],
        )
    )["failures"]


class PackedWordsTests(unittest.TestCase):
    def test_exchange_across_tiles(self):
        a = tiles()
        b = a.copy()
        b[0, 0, 0, 4:8], b[2, 0, 1, 1024:1028] = 3, 1
        self.assertEqual(
            check(a, b),
            [
                dict(
                    round=0,
                    inconsistent_copies=[1],
                    exchanged_words=[(0, 8), (2, 6144)],
                )
            ],
        )

    def test_mirrored_corruption_and_sign(self):
        a = tiles()
        b = a.copy()
        b[1, 0, 0, 0::1024] = -0.0
        self.assertEqual(
            check(a, b), [dict(round=0, inconsistent_copies=[], exchanged_words=None)]
        )
        a[0, 0, 0, 0] = 0
        a[0, 0, 0, 1024] = -0.0
        self.assertEqual(
            check(a, a),
            [dict(round=0, inconsistent_copies=[0, 1], exchanged_words=None)],
        )

    def test_partial_report_and_invalid_shape(self):
        a = tiles()
        b = a.copy()
        b[1, 0, 0, :16] = 0
        self.assertIsNone(check(a, b)[0]["exchanged_words"])
        self.assertEqual(check(a, a), [])
        with self.assertRaises(ValueError):
            check(a, b.astype(np.float32))
        with self.assertRaises(ValueError):
            list(copies(a[:2]))
        with self.assertRaises(ValueError):
            audit(dict(times=[[1], []], guards=True))
