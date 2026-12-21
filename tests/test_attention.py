import unittest
import numpy as np
from conversion.attention import build_attention
from conversion.verify_attention import CONFIGS, reference
from inference.hmm import _Reader, _graph
from test_pointwise import verify_records


class AttentionTest(unittest.TestCase):
    def test_layout(self):
        data = build_attention(3, 4, 2, 16, 100)
        graph = _graph(_Reader(data, 0, len(data)))
        self.assertEqual(graph["mem_usage"]["workspace"], [400])
        self.assertEqual(
            [o["shape"] for o in graph["output"]],
            [[3, 4, 16], [100, 2, 16], [100, 2, 16]],
        )

    def test_invalid(self):
        for args in [
            (3, 4, 2, 8, 2),
            (1, 3, 2, 4, 5),
            (0, 4, 2, 16, 5),
            (2, 2, 0, 4, 5),
        ]:
            with self.assertRaises(ValueError):
                build_attention(*args)

    def test_oracle(self):
        q = np.ones((4, 2, 2))
        k = np.ones((4, 1, 2))
        v = np.arange(8).reshape(4, 1, 2)
        expected = (v.cumsum(0) / np.arange(1, 5)[:, None, None]).repeat(2, 1)
        np.testing.assert_allclose(reference(q, k, v), expected)

    def test_sathex(self):
        verify_records(
            self, 58, [build_attention(t, h, g, d, t) for t, h, g, d in CONFIGS], 3e-7
        )
