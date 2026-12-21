"""M5.2. Check the actual instruction stream, memory accesses and board records."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from conversion.build_generated import build
from conversion.verify_generated import cases, digest, record, reference
from inference.hmm_executable import inspect_file
from inference.xh2_isa import decode
from inference.xh2_ops import inspect_operator
from inference.xh2_vector import compile_matmul, compile_vector, execute


def simulate(code, a, b, size, strides=(1, 1, 1), hart=0):
    """Interpret the emitted subset. Only permit exact table and array accesses."""
    regs = [0] * 32
    params, table = 0x10000, 0x1100000000
    src, other, dst = table + 4096, table + 8192, table + 12288
    csr = {0xCF2: hart, 0xCF3: params << 24}
    ptrs = {params + 352: table, table: src, table + 8: other, table + 16: dst}
    reads = {
        p + 4 * s * i: int(v)
        for p, s, x in ((src, strides[0], a), (other, strides[1], b))
        for i, v in enumerate(x.flat)
    }
    writes = {dst + 4 * strides[2] * i: None for i in range(size)}
    pc = 0
    end = []
    words = [decode(x) for (x,) in struct.iter_unpack("<I", code)]
    for _ in range(10000):
        if not 0 <= pc < len(code) or pc % 4:
            raise ValueError("Invalid program counter")
        op, d, a, b, v = words[pc // 4]
        x, y = regs[a or 0], regs[b or 0]
        pc += 4
        if op == "bne":
            if x != y:
                pc += v - 4
            continue
        if op == "sw":
            if writes[x + v] is not None:
                raise ValueError("Duplicate store")
            writes[x + v] = (y + 2**31) % 2**32 - 2**31
            continue
        if op == "system_ext":
            end.append(v)
            if end == [0xFD0, 0xFC0] and pc == len(code):
                return list(writes.values())
            continue
        value = {
            "csrrs": lambda: csr[v],
            "ld": lambda: ptrs[x + v],
            "lw": lambda: reads[x + v],
            "addi": lambda: x + v,
            "andi": lambda: x & v,
            "srli": lambda: x >> v,
            "lui": lambda: v,
            "mul": lambda: x * y,
            "add": lambda: x + y,
            "sub": lambda: x - y,
            "xor": lambda: x ^ y,
        }[op]()
        if d:
            regs[d] = value & ((1 << 64) - 1)
    raise ValueError("Did not finish")


class GeneratedTests(unittest.TestCase):
    def test_vector(self):
        a = np.array([2**31 - 1, -(2**31), -1, 34, 0], dtype="<i4")
        b = np.array([1, -1, 3, 0, 26], dtype="<i4")
        for op in ("add", "sub", "mul", "xor"):
            code = compile_vector(op, a.size, strides=(2, 3, 4))
            got = simulate(code, a, b, a.size, (2, 3, 4))
            self.assertEqual(got, reference(op, a, b).tolist())
            self.assertEqual(simulate(code, a, b, a.size, hart=15), [None] * a.size)

    def test_rectangular(self):
        a = np.arange(-6, 6, dtype="<i4").reshape(3, 4)
        b = np.arange(20, dtype="<i4").reshape(4, 5)
        y = simulate(compile_matmul(3, 4, 5), a, b, 15)
        self.assertEqual(y, (a @ b).ravel().tolist())

    def test_constant_split(self):
        for n in (1, 2047, 2048, 4095, 4096, 65536):
            code = compile_vector("add", n)
            init = [decode(x) for (x,) in struct.iter_unpack("<I", code)][9:-11]
            self.assertEqual(sum(i.imm for i in init), n)
            self.assertTrue(all(i.rd == 7 for i in init))

    def test_invalid_specs(self):
        for n in (-1, 0, 65537, True, 1.0):
            with self.assertRaises(ValueError):
                compile_vector("add", n)
        for s in ((0, 1, 1), (1,), (1, 1, 17), (1, False, 1)):
            with self.assertRaises(ValueError):
                compile_vector("xor", 1, strides=s)
        for dims in [(1, 1, 0), (65, 1, 1), (2, -1, 3)]:
            with self.assertRaises(ValueError):
                compile_matmul(*dims)
        for args in [("div", 1), ("matmul", 3), ("add", 3, 4)]:
            with self.assertRaises(ValueError):
                build(*args)

    def test_input_validation_before_upload(self):
        v = np.zeros(2, np.int32)
        for op, a, b in (
            ("add", v, v.astype(float)),
            ("mul", v, v[:1]),
            ("matmul", v, v),
            ("matmul", v[None], v[None]),
            ("add", v[:0], v[:0]),
        ):
            with self.assertRaises(ValueError):
                execute(None, op, a, b)

    def test_runtime_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m52.hmm"
            path.write_bytes(build("sub", 7, strides=(3, 4, 5)))
            g = inspect_file(path, full=True)[path.name]
            args = g["execution"]["inferred_arguments"]
            self.assertEqual([arg["size"] for arg in args], [84, 112, 0, 140])
            self.assertEqual(g["layout"]["unknown_slots"], [])
            self.assertNotIn("unassigned", g["layout"]["bytes_by_kind"])
            code = inspect_operator(path)
            self.assertEqual(code["functions"], 1)
            self.assertEqual(code["tail_bytes"], 0)
            self.assertEqual(
                code["upload_sha256"],
                digest(compile_vector("sub", 7, strides=(3, 4, 5))),
            )

    def test_board_records(self):
        path = (
            Path(__file__).resolve().parents[1] / "conversion/baselines/m52/sathex.json"
        )
        board = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual([r["device"] for r in board["devices"]], [0, 1])
        results = []
        for op, a, b, s in cases():
            row = record(op, a, b, s, reference(op, a, b))
            dims = (a.shape[0], a.shape[1], b.shape[1]) if op == "matmul" else (a.size,)
            row["hmm_sha256"] = digest(build(op, *dims, strides=s))
            results.append(row)
        self.assertEqual(board["results"], results)
        for device in board["devices"]:
            self.assertEqual(device["paths"], ["direct", "hmm0"])
            self.assertEqual(device["free_after"], device["free_before"])
            self.assertEqual(device["cases"], len(results))
            self.assertEqual(device["elements"], sum(r["elements"] for r in results))
