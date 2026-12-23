"""Check vector instruction encodings and DMA ordering before board runs."""

import unittest

import numpy as np
from conversion.verify_rvv import reference
from conversion.xh2_link import _section
from conversion.xh2_rvv import vector_tile


class RvvTests(unittest.TestCase):
    def test_tile(self):
        for rows in (0, 2, True, 8):
            with self.assertRaises(ValueError):
                vector_tile(rows)
        for rows in (1, 4):
            _, code = _section(vector_tile(rows))
            words = code.tolist()
            start = words.index(0xFF000073)
            stop = words.index(0xF0000073)
            body = words[start + 1 : stop]
            self.assertEqual(body.count(0x0083F057), 1)
            ops = [w for w in body if w & 127 in (7, 39, 87)]
            self.assertEqual(ops[:2], [0x0083F057, 0x02055407])
            if rows == 4:
                self.assertEqual(
                    ops[2:],
                    [
                        0x0205D487,
                        0x02065507,
                        0x0206D587,
                        0x92B355D7,
                        0x02A59557,
                        0x029514D7,
                        0x929354D7,
                        0x02849457,
                        0x02075427,
                    ],
                )
            else:
                self.assertEqual(ops[2:], [0x928414D7, 0x02849457, 0x0205D427])

    def test_half_reduce(self):
        x = np.array([1, 2, 3, 4], dtype="f2").reshape(1, 4, 1)
        self.assertEqual(reference(x).dtype, np.float16)
        self.assertEqual(reference(x).item(), np.float16(1 + (2 + 3 + 4 / 64) / 64))
