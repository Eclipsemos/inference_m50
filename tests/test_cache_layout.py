"""Exercise checkpoint copies using small host buffers in both K layouts."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from inference import mtp, sampling


class CacheLayout(unittest.TestCase):
    def test_restore_partial_block(self):
        for transposed in (True, False):
            with self.subTest(transposed=transposed):
                self.check_layout(transposed)

    def check_layout(self, transposed):
        runtime = MagicMock()
        runtime.get_device_num.return_value = 1
        prefill, decode = MagicMock(), MagicMock()
        runtime.load.side_effect = [prefill, decode]
        for graph, length in ((prefill, 4), (decode, 1)):
            graph.get_input_info.return_value.shape = (1, length, 8)

        class Tensor:
            def __init__(self, transpose):
                stride = (64, 32, 1, 8) if transpose else (64, 32, 4, 1)
                self.info = SimpleNamespace(shape=(1, 2, 8, 4), stride=stride)
                self.data = np.arange(64, dtype=np.uint8)

            def buffer(self):
                return self

            def copy_to_host(self, data, offset):
                data[:] = self.data[offset : offset + len(data)]

            def copy_from_host(self, data, offset):
                self.data[offset : offset + len(data)] = data

        k, v = Tensor(transposed), Tensor(False)
        inputs = {"model_layers_0_kcache_input": k, "model_layers_0_vcache_input": v}
        prefill.get_num_inputs.return_value = len(inputs)
        prefill.get_input_name.side_effect = list(inputs)
        prefill.get_dev_input.side_effect = inputs.__getitem__
        prefill.get_num_outputs.return_value = 0
        model = SimpleNamespace(
            path=Path("test.gguf"),
            embedding=np.zeros((10, 8)),
            files={"prefill.hmm": (0, 1), "decoder.hmm": (1, 1)},
            info={"name": "qwen3.5-0.8b_decode", "context_length": 8},
        )
        with patch.dict(
            sys.modules,
            mtp=mtp,
            sampling=sampling,
            tcim_lite=SimpleNamespace(runtime=runtime),
        ):
            from inference.engine import QwenEngine

            engine = QwenEngine(model, 0)
        ids = [1] * 5
        engine._save(ids, None)
        k.data[:] = v.data[:] = 0
        engine._prompt(ids, True, None)
        expected = np.arange(64, dtype=np.uint8).reshape(2, 32)
        expected[:, :16] = 0
        np.testing.assert_array_equal(v.data, expected.ravel())
        np.testing.assert_array_equal(
            k.data, np.zeros(64) if transposed else expected.ravel()
        )


if __name__ == "__main__":
    unittest.main()
