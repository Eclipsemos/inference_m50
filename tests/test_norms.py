import unittest
import numpy as np
from conversion.norms import build_rms, build_softmax, build_rope, rotary_table
from test_pointwise import verify_records


class Norms(unittest.TestCase):
    def test_phase(self):
        full = rotary_table(11, 32, theta=1e6)
        np.testing.assert_array_equal(full[7:], rotary_table(4, 32, 7, 1e6))
        np.testing.assert_allclose((full**2).sum(-1), 1, atol=2e-7)
        np.testing.assert_array_equal(full[0, :, 0], np.ones(16))

    def test_invalid(self):
        for fn, args in [
            (build_rope, (1, 2, 3)),
            (rotary_table, (1, 0)),
            (rotary_table, (2, 4, -1)),
            (build_rms, ((2, 3), 0)),
            (build_rms, ((2, 3), np.nan)),
        ]:
            with self.assertRaises(ValueError):
                fn(*args)
        for shape in ((3, 2), (2, 3, 4), (0, 1)):
            with self.assertRaises(ValueError):
                build_softmax(shape, causal=True)

    def test_board(self):
        blobs = [build_rms((4, n)) for n in (1, 65, 1024)]
        blobs.extend([build_rope(5, 3, 64)] * 2)
        blobs.extend(
            build_softmax(s, causal=m)
            for s, m in [
                ((3, 1), False),
                ((3, 4, 129), False),
                ((5, 5), True),
                ((5, 37), True),
            ]
        )
        verify_records(self, 57, blobs, 1e-6)
