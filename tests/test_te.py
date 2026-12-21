"""Offline checks of M5.3 descriptors, dispatch and saved SatHex results."""

from collections import Counter
import json
from pathlib import Path
from statistics import median
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from conversion.build_te import build
from conversion.trace_matmul import compare, DEFAULT, RELOCATED, trace
from conversion.verify_te import digest, samples
from inference.hmm_executable import inspect_file
from inference.xh2_isa import PACKETS, F3
from inference.xh2_ops import inspect_operator
from inference.xh2_packet import parameters
from inference.xh2_runtime import Module
from inference.xh2_te import Address, WORK_BYTES, schedule
from inference.xh2_te_codegen import generate, WORKSPACE_OFFSET

ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines/m53"
DISPATCH = json.loads((ROOT / "dispatch.json").read_text(encoding="utf8"))


class TensorSchedule(unittest.TestCase):
    def test_execution_roles(self):
        for h in range(32):
            rows = list(schedule(h))
            self.assertEqual(rows[-2:], [(0xFD0,), (0xFC0,)])
            counts = Counter(r[0] for r in rows)
            self.assertEqual(counts[57], 4)
            self.assertEqual(counts[8], 0 if h % 4 else 16)
            self.assertEqual(counts[52], 0 if h % 4 else 2)
            self.assertEqual(counts[4], 0 if h % 4 else 1 + 2 * (h % 16 == 0))
            for f, *args in rows:
                if f in PACKETS:
                    self.assertEqual(len(args), sum(F3[k] - 1 for k in PACKETS[f]))
        for h in (-1, 32, False):
            with self.assertRaises(ValueError):
                list(schedule(h))

    def test_addresses(self):
        data = parameters(0x2000000, DEFAULT[3], 0x3000000, 3)
        self.assertEqual(
            struct.unpack_from("<Q", data, WORKSPACE_OFFSET)[0], DEFAULT[3]
        )
        for h in range(0, 32, 4):
            core, tile = h // 16, h // 4 % 4
            addrs = [x for row in schedule(h) for x in row if isinstance(x, Address)]
            refs = [
                Address(3, (tile * 2 + core) * 8192),
                Address(3, tile * 16384),
                Address(2, 0x70000400000000 + core * 32 + tile),
            ]
            if not tile:
                refs = [
                    Address(0, core * 65536),
                    refs[0],
                    Address(1, core * 65536),
                    *refs[1:],
                ]
            self.assertEqual(addrs, refs)
        for i in range(4):
            addresses = list(DEFAULT)
            addresses[i] += 64
            changed = Counter()
            for h in range(32):
                expected = trace(generate()[0], h)
                actual = trace(generate()[0], h, addresses)
                for old, new in zip(expected, actual, strict=True):
                    if old != new:
                        self.assertEqual(new, (*old[:3], old[3] + 1))
                        changed[old[1]] += 1
            self.assertEqual(changed, ({5: 2}, {5: 2}, {1: 8}, {1: 8, 5: 8})[i])

    def test_reference_streams(self):
        image, size = generate()
        self.assertEqual(size, DISPATCH["code_bytes"])
        self.assertEqual(digest(image), DISPATCH["generated_upload"])
        self.assertNotEqual(digest(image), DISPATCH["reference_upload"])
        for name, buffers in (("default", DEFAULT), ("relocated", RELOCATED)):
            self.assertEqual(compare(image, image, buffers), DISPATCH[name])

    def test_reject_invalid_trace(self):
        image, size = generate()
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            list(trace(image[:size], 0))
        with self.assertRaisesRegex(ValueError, "aligned"):
            list(trace(image, 0, [1, 2, 3, 4]))
        bad = bytearray(image)
        bad[-8] ^= 1
        with self.assertRaisesRegex(ValueError, "Dispatch mismatch"):
            compare(image, bad, DEFAULT)

    def test_artifact(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "te.hmm"
            path.write_bytes(build())
            graph = inspect_file(path, full=True)[path.name]
            execinfo = graph["execution"]
            self.assertEqual((execinfo["core_num"], execinfo["weight_count"]), (2, 0))
            self.assertEqual(execinfo["workspace"]["size"], WORK_BYTES)
            a, b, _, y = execinfo["inferred_arguments"]
            self.assertEqual(a["stride"], [8388608, 4096, 2])
            self.assertEqual(y["stride"], a["stride"])
            self.assertEqual(b["stride"], [8388608, 2, 4096])
            self.assertEqual(y["block"], [1, 1, 128])
            row = inspect_operator(path)
            self.assertEqual(row["upload_sha256"], DISPATCH["generated_upload"])
            self.assertEqual(row["words"] * 4, DISPATCH["code_bytes"])
            self.assertEqual(row["groups"][8], 128)
            self.assertEqual(row["groups"][52], 16)
            self.assertNotIn("mul", row["instructions"])

    def test_alignment_rejected_before_io(self):
        workspace = SimpleNamespace(ipu=127, size=WORK_BYTES)
        module = Module.__new__(Module)
        module.generated_te = True
        module.manager = SimpleNamespace(workspace=workspace)
        module.workspace_size = WORK_BYTES
        module.io = None
        with self.assertRaisesRegex(ValueError, "workspace"):
            module.run()
        workspace.ipu = 128
        module.inputs = {"a": None}
        module.outputs = {}
        module.get_dev_input = lambda n: SimpleNamespace(
            buffer=lambda: SimpleNamespace(ipu=65)
        )
        with self.assertRaisesRegex(ValueError, "64-byte"):
            module.run()

    def test_standalone_cases(self):
        with patch("conversion.verify_te.N", 8):
            cases = list(samples(False))
            self.assertEqual(len(cases), 3)
            for name, a, b, expected in cases:
                self.assertIsNotNone(expected)
                self.assertTrue((a @ b == expected).all(), name)
            self.assertIsNone(list(samples(True))[-1][-1])

    def test_board(self):
        data = [json.loads(s) for s in (ROOT / "sathex.jsonl").read_text().splitlines()]
        self.assertEqual(Counter(r["device"] for r in data), {0: 3, 1: 3})
        for r in data:
            self.assertEqual(r["hmm_sha256"], digest(build()))
            self.assertEqual(
                r["upload_sha256"]["generated"], DISPATCH["generated_upload"]
            )
            self.assertEqual(r["free_before"], r["free_after"])
            for label, times in r["timings_ns"].items():
                self.assertEqual(median(times), r["median_ns"][label])
            if "reference" in r["timings_ns"]:
                self.assertEqual(
                    r["upload_sha256"]["reference"], DISPATCH["reference_upload"]
                )
                self.assertEqual(r["results"]["fractional"]["oracle"], "reference")
            self.assertIn("permutation", r["results"])
            for name, out in r["results"].items():
                self.assertEqual(out["elements"], 2048**2)
                self.assertEqual(out, data[0]["results"][name])
