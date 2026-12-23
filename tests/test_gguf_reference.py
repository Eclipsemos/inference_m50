import unittest
from unittest.mock import Mock

import numpy as np

from conversion.verify_gguf_reference import ForcedGGUF


class TestForcedGGUF(unittest.TestCase):
    def test_forced_history(self):
        engine = Mock(block=1)
        engine.prefill.get_backend_name.return_value = "Xh2Driver"
        engine.stats.cached = 0
        engine._prompt.return_value = (np.array([1, 2]), None)
        output = engine.decode.get_output.return_value
        output.numpy.return_value = np.array([[[2, 3]]])
        model = ForcedGGUF(engine)
        model.reset()
        model.prefill([4, 5])
        np.testing.assert_array_equal(model.forward(6), [1, 2])
        engine._prompt.assert_called_once_with([4, 5, 6], False, None)
        np.testing.assert_array_equal(model.forward(0), [2, 3])
        engine._run.assert_called_once_with(engine.decode, [0], 3, None)
        model.forward(2)
        engine._run.assert_called_with(engine.decode, [2], 4, None)
        model.reset()
        model.prefill([])
        model.forward(3)
        engine._prompt.assert_called_with([3], False, None)
        self.assertEqual(model.position, 1)
        engine.stats.cached = 1
        model.prefill([1])
        with self.assertRaises(ValueError):
            model.forward(0)
