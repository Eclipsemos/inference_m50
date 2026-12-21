"""Synthetic instruction streams plus the compact M5.1 corpus records."""

import json
from pathlib import Path
import struct
import unittest

from conversion.check_operators import sparse_delta
from inference.xh2_isa import decode, destination, PACKETS, SHORT
from inference.xh2_ops import analyze


BASE = 0x40000
RET = 0x8067
LOAD = [0x0CD5307B, 0x0AC7B07B, 0x08E5B07B]
ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines/m51"


def image(words, symbols=True, tail=b"primitive_demo\0"):
    code = struct.pack(f"<{len(words)}I", *words)
    funcs = (
        [
            dict(
                type=2,
                address=BASE,
                bytes=len(code),
                name="primitive_hmint_load_3_tile0_hartid0",
            )
        ]
        if symbols
        else []
    )
    return dict(
        programs=[dict(address=BASE)],
        load_index=0,
        entry=BASE,
        upload_bytes=len(code + tail),
        symbols=funcs,
    ), code + tail


def records(file):
    return [
        json.loads(line)
        for line in (ROOT / file).read_text(encoding="utf8").splitlines()
    ]


class InstructionTests(unittest.TestCase):
    def test_signed_immediates_and_jump(self):
        self.assertEqual(decode(0xFEA13C23).imm, -8)
        self.assertEqual(decode(0xFE000EE3).imm, -4)
        self.assertEqual(decode(0xFFDFF06F).imm, -4)
        self.assertEqual(decode(0x80000537).imm, -2147483648)
        self.assertEqual(decode(0x03F51513).imm, 63)
        self.assertEqual(
            destination(0x400D8, decode(0x028080E7), decode(0x97)), 0x400FC
        )
        self.assertIsNone(destination(0x400D8, decode(RET), None))

    def test_bad_encoding(self):
        for x in (
            0,
            0xFFFFFFFF,
            0x0205151B,
            0xF1000073,
            0x8005A0FB,
            0x8015A07B,
            0x8005B07B,
            1 << 32,
        ):
            with self.subTest(x=x), self.assertRaises(ValueError):
                decode(x)

    def test_named_and_interleaved(self):
        code = [0xFFF00513, LOAD[0], 0x13, *LOAD[1:], RET]
        got = analyze(*image(code), pc=BASE + 4, count=1, full=True)
        self.assertEqual(got["groups"], {4: 1})
        self.assertEqual(got["primitives"]["hmint_load"], {"functions": 1, "4": 1})
        self.assertEqual(got["symbols"][0]["index"], 3)
        self.assertEqual(got["interleaved_groups"], 1)
        word = got["window"][0]
        self.assertEqual((word["rs1"], word["rs2"], word["funct7"]), (10, 13, 6))
        self.assertEqual(word["rs1_value"], (1 << 64) - 1)
        self.assertIsNone(word["rs2_value"])

    def test_invalidate_constants(self):
        for value in (0x00053503, 0x0040006F, 0x00007057, 0xFC000073):
            data = image([0x00100513, value, *LOAD, RET])
            self.assertIsNone(analyze(*data, pc=BASE + 8)["window"][0]["rs1_value"])

    def test_edges(self):
        elf, code = image([0x97, 0x008080E7, RET])
        with self.assertRaisesRegex(ValueError, "entries"):
            analyze(elf, code)
        elf["symbols"][0]["bytes"] = 8
        elf["symbols"].append(
            dict(type=2, address=BASE + 8, bytes=4, name="kernel_entry")
        )
        result = analyze(elf, code, full=True, pc=BASE + 4)
        self.assertEqual(result["window"][0]["target_name"], "kernel_entry")
        self.assertEqual(
            result["flow"]["edges"], [dict(source=BASE, target=BASE + 8, sites=1)]
        )

    def test_stripped_boundary(self):
        elf, data = image([*LOAD, RET], False)
        result = analyze(elf, data)
        self.assertEqual(result["end"], BASE + 16)
        self.assertEqual(result["boundary"], "candidate")
        self.assertEqual(result["markers"], ["primitive_demo"])
        for pc in (BASE - 4, BASE + 1, BASE + 16):
            with self.assertRaises(ValueError):
                analyze(elf, data, pc=pc)
        for pair in (
            image([RET], False, b""),
            image([0x13], False),
            image([RET], False, b"\0" * 8),
        ):
            with self.assertRaises(ValueError):
                analyze(*pair)

    def test_reject_incomplete_and_invalid_paths(self):
        for words in (
            LOAD[:1],
            LOAD[1:],
            LOAD[::-1],
            [LOAD[0], RET, *LOAD[1:]],
            [0x0080006F, *LOAD, RET],
            [0x0040006F],
            [0x0020006F],
        ):
            with self.subTest(words=words), self.assertRaises(ValueError):
                analyze(*image(words))

    def test_short_variants(self):
        for seq in SHORT:
            words = [(f << 25) | 0x307B for f in seq]
            got = analyze(*image(words))
            self.assertEqual(got["groups"], {seq[-1]: 1})
            self.assertEqual(sum(got["short_groups"].values()), 1)

    def test_sparse_pairs(self):
        d = sparse_delta([1, None, 0], [1 | (1 << 61), 0, None])
        self.assertEqual((d["matched"], d["unknown"]), (1, 2))
        for a, b in [([0], [0]), ([None], [0]), ([0], []), ([1 << 61], [0])]:
            with self.assertRaises(ValueError):
                sparse_delta(a, b)


class CorpusTests(unittest.TestCase):
    def test_reference_transform(self):
        import numpy as np
        from conversion.verify_matmul_ops import inputs

        a, b, expected = inputs(32)
        np.testing.assert_array_equal(a.astype(np.int32) @ b.astype(np.int32), expected)
        with self.assertRaises(ValueError):
            inputs(15)

    def setUp(self):
        self.rows = {r["file"]: r for r in records("operators.jsonl")}

    def test_coverage(self):
        self.assertEqual(len(self.rows), 13)
        keys = set()
        for row in self.rows.values():
            self.assertEqual(row["words"] * 4, row["end"] - row["base"])
            self.assertEqual(row["words"], sum(row["instructions"].values()))
            groups = row["groups"]
            keys.update(map(int, groups))
            words = sum(len(PACKETS[int(k)]) * n for k, n in groups.items())
            for short, n in row["short_groups"].items():
                seq = tuple(map(int, short.split(",")))
                self.assertIn(seq, SHORT)
                words -= (len(PACKETS[seq[-1]]) - len(seq)) * n
            self.assertEqual(words, row["instructions"]["custom"])
        self.assertEqual(keys, set(PACKETS))

    def test_independent_decoder(self):
        refs = records("capstone.jsonl")
        self.assertEqual(len(refs), 11)
        for ref in refs:
            row = self.rows[ref["file"]]
            self.assertEqual(row["upload_sha256"], ref["upload_sha256"])
            self.assertEqual(row["boundary"], ref["boundary"])
            self.assertEqual(
                row["words"],
                ref["standard"] + ref["excluded_custom"] + ref["excluded_system"],
            )
            self.assertEqual(
                ref["displacements"],
                row["instructions"]["jal"] + row["flow"]["counts"]["branch"],
            )
        self.assertEqual(self.rows["xh2_compute.hmm"]["primitives"]["xh2_te"]["8"], 512)

    def test_matmul_and_sparse(self):
        board = records("sathex.jsonl")
        self.assertEqual({r["device"] for r in board}, {0, 1})
        self.assertEqual(len({r["result_sha256"] for r in board}), 1)
        for r in board:
            row = self.rows[r["file"]]
            self.assertEqual(row["upload_sha256"], r["upload_sha256"])
            self.assertEqual(row["groups"], r["groups"])
            self.assertEqual((r["max_error"], r["elements"]), (0, 2048**2))
        for n, tiles in ((2048, 2), (4096, 16)):
            self.assertEqual(self.rows[f"matmul_{n}.hmm"]["mlir"]["fused_te"], tiles)
        for suffix in ("", "_no_load_store"):
            r = self.rows[f"xh2_conv_int8{suffix}.hmm"]
            delta = r["te_delta"]
            self.assertEqual((delta["matched"], delta["unknown"]), (1732, 292))
            self.assertEqual(delta["xor"], hex(1 << 61))
            self.assertEqual(r["groups"], self.rows[delta["reference"]]["groups"])
