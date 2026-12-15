"""Check the board probe's sampling and timing calculations on the host."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from inference.bench_matmul import benchmark, check_output


class MatmulChecks(unittest.TestCase):
    def test_reject_incorrect_result(self):
        a = np.eye(64, dtype=np.float16)[None, ...]
        check_output(a, a, a)
        with self.assertRaises(ValueError):
            check_output(a, a, np.zeros_like(a))
        y = a.copy()
        y[0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            check_output(a, a, y)

    def test_timing_and_checksum(self):
        class HostModule:
            runs = 0

            def get_input_info(self, name):
                return SimpleNamespace(shape=(1, 32, 32), dtype=np.float16)

            get_output_info = get_input_info

            def set_input(self, name, value):
                setattr(self, name, value)

            def run(self, sync):
                assert sync
                self.runs += 1

            def get_output(self, name):
                return SimpleNamespace(numpy=lambda: self.a @ self.b)

        module = HostModule()
        runtime = SimpleNamespace(Option=int, load=lambda path, opt: module)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.hmm"
            path.write_bytes(b"test")
            report = dict(
                sha256=hashlib.sha256(b"test").hexdigest(),
                n=32,
                graph={"info": {"core_num": 2}},
                precision="G32E8",
            )
            path.with_suffix(".json").write_text(json.dumps(report))
            with patch.dict(sys.modules, tcim_lite=SimpleNamespace(runtime=runtime)):
                with patch(
                    "inference.bench_matmul.perf_counter_ns",
                    side_effect=[0, 100, 300, 600, 800, 1000],
                ):
                    result = benchmark(path, 0, 2, 3)
                self.assertEqual(module.runs, 5)
                self.assertEqual(result["median_ms"], 0.0002)
                self.assertAlmostEqual(result["effective_tops"], 0.32768)
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    benchmark(path, 0, 1, 1)


if __name__ == "__main__":
    unittest.main()
