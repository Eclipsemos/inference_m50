"""Host checks for computing_perf audit and throughput reporting."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from conversion.prepare_conv import check_source
from inference.bench_conv import benchmark, check_model, run


class ConvChecks(unittest.TestCase):
    def test_primitives(self):
        conv = "primitive_xh2_pipelined_conv2d(ctx, /*sparseEnabled=*/1);"
        cast = "primitive_xh2_bfp_cast(ctx, /*BfpType=g32e8*/1);"
        self.assertEqual(check_source(conv, True, True), {"pipelined_conv2d": 1})
        self.assertEqual(check_source(cast + conv, True, False)["bfp_cast"], 1)
        with self.assertRaises(ValueError):
            check_source(cast + conv, True, True)
        with self.assertRaises(ValueError):
            check_source(conv, False, True)
        with self.assertRaises(ValueError):
            check_source(conv, True, False)

    def test_timing_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xh2_conv_dense.hmm"
            path.write_bytes(b"model")
            info = dict(name=path.stem, target="xh2", core_num=1)
            report = dict(
                mode="dense",
                sparse=False,
                te_only=False,
                ops=1236950581248,
                graph={"info": info},
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            meta = path.with_suffix(".json")
            meta.write_text(json.dumps(report))
            times = [(1, 0.8), (6, 5), (8, 7), (4, 3)]
            with patch("inference.bench_conv.run", side_effect=times) as mock:
                result = benchmark(path, 1, 512, 3, 120)
            self.assertEqual(mock.call_count, 4)
            self.assertEqual(mock.call_args_list[0].args[2], 4)
            self.assertEqual(result["seconds_to_join"], [6, 8, 4])
            self.assertAlmostEqual(
                result["median_trillion_ops_per_s"], 512 * 1.236950581248 / 6
            )
            self.assertAlmostEqual(
                result["median_trillion_ops_per_s_to_sync"], 512 * 1.236950581248 / 5
            )
            report["ops"] *= 2
            meta.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "metadata"):
                check_model(path)
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "checksum"):
                check_model(path)

    def test_incomplete_batch(self):
        with self.assertRaises(ValueError):
            run(None, 0, 5, 1)
