"""M5.4 offline schedule, physical layout, tiling and SatHex regressions."""

from collections import Counter
import json
from math import prod
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from conversion.build_te import build, build_shape
from conversion.te_matmul import MatMul, MatMulPlan
from conversion.trace_matmul import DEFAULT, RELOCATED, compare
from conversion.verify_te import digest
from conversion.verify_te_shapes import CASES, sample
from inference.hmm import _graph, _Reader
from inference.xh2_ops import inspect_operator
from inference.xh2_runtime import Info, Module
from inference.xh2_te import schedule
from inference.xh2_te_codegen import generate

BASE = Path(__file__).resolve().parents[1] / "conversion/baselines/m54"
DISPATCH = json.loads((BASE / "dispatch.json").read_text())


def records(name):
    return [json.loads(s) for s in (BASE / name).read_text().splitlines()]


class NativeLarge(unittest.TestCase):
    def test_streams(self):
        image, code = generate(4096)
        self.assertEqual(digest(image), DISPATCH["generated_upload"])
        self.assertEqual(
            (code, len(image)), (DISPATCH["code_bytes"], DISPATCH["upload_bytes"])
        )
        self.assertNotEqual(digest(image), DISPATCH["reference_upload"])
        for key, buffers in (("default", DEFAULT), ("relocated", RELOCATED)):
            self.assertEqual(compare(image, image, buffers), DISPATCH[key])
        for h in range(32):
            counts = Counter(r[0] for r in schedule(h, 4096))
            self.assertEqual(counts[8], 0 if h % 4 else 512)
            self.assertEqual(counts[57], 4)

    def test_elf_symbols(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.hmm"
            p.write_bytes(build(4096))
            row = inspect_operator(p)
            self.assertEqual(row["flow"]["call_targets"], 8)
            self.assertEqual(row["groups"][8], 512)
            self.assertEqual(row["words"] * 4, DISPATCH["code_bytes"])

    def test_bad_dimensions(self):
        for x in [0, 1.0, False, -1]:
            with self.assertRaises(ValueError):
                MatMulPlan(7, x, 9)
            with self.assertRaises(ValueError):
                build_shape(x, 8, 9)
        with self.assertRaises(ValueError):
            build_shape(1, 2, 4097)
        with self.assertRaises(ValueError):
            build(1024)
        with self.assertRaises(ValueError):
            generate(4096.0)

    def test_shape_and_padding(self):
        for m, k, n, tile in [
            (37, 127, 259, 2048),
            (1, 2048, 2, 2048),
            (2051, 2077, 73, 4096),
        ]:
            data = build_shape(m, k, n)
            g = _graph(_Reader(data, 0, len(data)))
            self.assertEqual(g["mem_usage"]["workspace"], [tile**2])
            size = 2 * tile**2
            self.assertEqual(g["mem_usage"]["inout"], [size] * 3)
            self.assertEqual(g["output"][0]["shape"], [1, m, n])
            for tensor, shape in zip(g["input"], [(1, m, k), (1, k, n)], strict=True):
                info = Info.parse(tensor, size)
                self.assertEqual(info.shape, shape)
                name = tensor["name"]
                module = Module.__new__(Module)
                module.generated_te = True
                module.inputs = {name: info}
                module.sync = Mock()
                module.get_dev_input = Mock()
                module.set_input(name, np.ones(shape, np.float16))
                raw = module.get_dev_input().buffer().copy_from_host.call_args.args[0]
                self.assertEqual(raw.nbytes, size)
                physical = raw.view(np.float16).reshape(tile, tile)
                if name == "b":
                    physical = physical.T
                self.assertTrue(np.all(physical[: shape[1], : shape[2]] == 1))
                self.assertEqual(np.count_nonzero(physical), prod(shape))


class Tiling(unittest.TestCase):
    def test_grid(self):
        for dims, tile, grid in [
            ((2048, 2048, 2048), 2048, (1, 1, 1)),
            ((1, 2049, 1), 4096, (1, 1, 1)),
            ((2051, 4099, 2053), 2048, (2, 3, 2)),
            ((8192, 8192, 8192), 4096, (2, 2, 2)),
        ]:
            plan = MatMulPlan(*dims)
            self.assertEqual((plan.tile, plan.grid), (tile, grid))

    @patch("conversion.te_matmul.N", 4)
    @patch("conversion.te_matmul.LARGE", 8)
    def test_small_grids(self):
        for dims in [(9, 3, 11), (5, 9, 7), (11, 15, 12), (9, 16, 11), (16, 16, 16)]:
            a, b, expected = sample(dims)
            op = MatMul(MatMulPlan(*dims), None)

            def multiply(left, right):
                self.assertEqual(left.shape, right.shape)
                self.assertEqual(left.shape, (op.plan.tile,) * 2)
                return left @ right

            op._product = Mock(side_effect=multiply)
            np.testing.assert_array_equal(op(a, b), expected)
            self.assertEqual(op._product.call_count, prod(op.plan.grid))

    def test_split_k_rounds_only_once(self):
        op = MatMul(MatMulPlan(1, 4097, 1), None)
        op._product = Mock(
            side_effect=[np.array([[x]], np.float16) for x in (2048, 1, -2048)]
        )
        a = np.zeros((1, 4097), np.float16)
        self.assertEqual(op(a, a.T).item(), 1)
        for bad in [a.T, a.astype(np.float32), a[None]]:
            with self.assertRaises(ValueError):
                op(bad, a.T)
        self.assertEqual(op._product.call_count, 3)

    def test_sathex_shapes(self):
        rows = records("shapes.jsonl")
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(r["results"], rows[0]["results"])
        for case, res in zip(CASES, rows[0]["results"], strict=True):
            plan = MatMulPlan(*case)
            self.assertEqual(tuple(res["shape"]), case)
            self.assertEqual(res["tile"], plan.tile)
            self.assertEqual(res["launches"], prod(plan.grid))
            self.assertEqual(res["elements"], plan.m * plan.n)
            self.assertEqual(res["output_sha256"], digest(sample(case)[2].tobytes()))

    def test_sathex_native(self):
        rows = records("sathex.jsonl")
        self.assertEqual(Counter(r["device"] for r in rows), {0: 2, 1: 2})
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(r["hmm_sha256"], digest(build(4096)))
            self.assertEqual(r["results"], rows[0]["results"])
            self.assertEqual(r["results"]["fractional"]["oracle"], "reference")
            for kind in ("generated", "reference"):
                self.assertEqual(r["upload_sha256"][kind], DISPATCH[kind + "_upload"])
                times = r["timings_ns"][kind]
                self.assertEqual(len(times), 51)
                self.assertEqual(median(times), r["median_ns"][kind])
