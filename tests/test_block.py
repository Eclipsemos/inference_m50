import unittest
import numpy as np

from conversion.block import Config, lower_block
from conversion.verify_block import CONFIGS, example, reference
from inference.hmm import _Reader, _graph
from test_pointwise import verify_records


class BlockTest(unittest.TestCase):
    def test_steps(self):
        for cfg in CONFIGS:
            weights, x = example(cfg)
            known = set(cfg.pack(weights)) | {"x", "position", "phase"}
            for step in lower_block(cfg, len(x)):
                graph = _graph(_Reader(step.data, 0, len(step.data)))
                self.assertEqual(len(step.inputs), len(graph["input"]))
                self.assertEqual(len(step.outputs), len(graph["output"]))
                self.assertFalse(known.intersection(step.outputs))
                self.assertTrue(set(step.inputs) <= known)
                known.update(step.outputs)
            self.assertTrue({"keys", "values", "y"} <= known)

    def test_invalid(self):
        for args in [(3, 2, 16, 64, 5), (4, 2, 3, 64, 8), (4, 2, 8, 32, 5, 3)]:
            with self.assertRaises(ValueError):
                Config(*args)
        cfg = CONFIGS[0]
        weights, _ = example(cfg)
        weights["gate"] = weights["gate"].T
        with self.assertRaises(ValueError):
            cfg.pack(weights)
        with self.assertRaises(ValueError):
            lower_block(cfg, cfg.capacity + 1)

    def test_causal(self):
        cfg = CONFIGS[0]
        w, x = example(cfg)
        np.testing.assert_allclose(
            reference(cfg, w, x)["y"][:3],
            reference(cfg, w, x[:3])["y"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_sathex(self):
        verify_records(
            self,
            59,
            [b"".join(s.data for s in lower_block(c, c.capacity)) for c in CONFIGS],
            2e-6,
        )
