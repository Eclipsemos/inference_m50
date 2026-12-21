"""Backend selection on CPU and optional XH2 MatMul interface checks."""

import gc
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from inference import m50_runtime


class RuntimeChoice(unittest.TestCase):
    def test_default(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(m50_runtime, "import_module") as load,
        ):
            self.assertIs(m50_runtime.get_runtime(), load.return_value)
            load.assert_called_once_with(".xh2_runtime", "inference")

    def test_explicit_vendor(self):
        vendor = object()
        with (
            patch.dict(os.environ, M50_RUNTIME="vendor"),
            patch.dict(sys.modules, tcim_lite=SimpleNamespace(runtime=vendor)),
        ):
            self.assertIs(m50_runtime.get_runtime(), vendor)

    def test_explicit_native(self):
        with (
            patch.dict(os.environ, M50_RUNTIME="native"),
            patch.object(m50_runtime, "import_module") as load,
        ):
            self.assertIs(m50_runtime.get_runtime(), load.return_value)
            load.assert_called_once_with("._m50_native", "inference")
            load.side_effect = ImportError("missing runtime library")
            with self.assertRaisesRegex(ImportError, "missing runtime library"):
                m50_runtime.get_runtime()

    def test_reject_typo(self):
        with patch.dict(os.environ, M50_RUNTIME="nativ"):
            with self.assertRaisesRegex(ValueError, "M50_RUNTIME"):
                m50_runtime.get_runtime()


MATMUL = os.environ.get("M50_TEST_MATMUL")


@unittest.skipUnless(MATMUL, "Set M50_TEST_MATMUL to the compiled 2048 MatMul on XH2")
class NativeMatmul(unittest.TestCase):
    def test_stream_and_storage(self):
        from inference.bench_matmul import benchmark

        device = int(os.environ.get("M50_TEST_DEVICE", "0"))
        with patch.dict(
            os.environ, M50_RUNTIME=os.environ.get("M50_RUNTIME", "driver")
        ):
            rt = m50_runtime.get_runtime()
            benchmark(Path(MATMUL), device, 1, 2)
        option = rt.Option(device)
        option.set_model_offset(0, Path(MATMUL).stat().st_size + 1)
        with self.assertRaises(ValueError):
            rt.load(MATMUL, option)
        mod = rt.load(MATMUL, rt.Option(device))
        info = mod.get_input_info("a")
        size = info.mem_size
        arena = rt.Buffer.allocate(2 * size, device)
        with self.assertRaisesRegex(ValueError, "extent"):
            arena.tensor(info, size + 1, size)
        with self.assertRaisesRegex(ValueError, "extent"):
            arena.tensor(info, 0, size - 1)
        # After this scope the module is the only owner of both views.
        mod.bind_cache("a", arena.tensor(info, 0, size))
        mod.bind_cache("b", arena.tensor(mod.get_input_info("b"), size, size))
        del arena
        gc.collect()
        a = np.eye(2048, dtype=np.float16)[None]
        b = (
            (np.arange(2048**2, dtype=np.int32) % 3)
            .astype(np.float16)
            .reshape(1, 2048, 2048)
            .transpose(0, 2, 1)
        )
        with self.assertRaisesRegex(ValueError, "dtype"):
            mod.set_input("a", a.astype(np.float32))
        with self.assertRaisesRegex(ValueError, "shape"):
            mod.set_input("a", a[0])
        buf = mod.get_dev_input("a").buffer()
        with self.assertRaisesRegex(ValueError, "exceeds"):
            buf.copy_to_host(a, 1)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            buf.copy_from_host(b)
        with self.assertRaisesRegex(ValueError, "host ND"):
            mod.get_dev_input("a").numpy()
        mod.set_stream(rt.Stream(True))
        mod.set_input("a", a)
        mod.set_input("b", b)
        mod.run(False, rt.RunOption(1))
        mod.sync()
        result = mod.get_output("y").numpy()
        del mod, buf
        gc.collect()
        np.testing.assert_allclose(result, b, atol=0.5, rtol=0)
