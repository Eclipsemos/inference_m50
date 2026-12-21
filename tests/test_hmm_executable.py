"""M5.0 parser checks using only synthetic bytes and recorded metadata."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from conversion.check_executables import check, inventory
from inference.hmm import _Reader
from inference.hmm_executable import inspect_file, graphs
from inference.hmm_layout import layout
from inference.hmms_schedule import _partition
from inference.xh2_elf import _symbols, verify_tables
from test_hmm import container, execution_graph, gguf, multi, pack, tensor


def program(*, axis=0, missing=False, wrong_size=False):
    data = execution_graph()

    def port(name, size=8):
        return {0: tensor() | {2: name, 3: pack("IQ", 1, size), 4: size * 2}}

    ops = []
    outputs = []
    for i in range(2):
        name = f"child{i}"
        result = port(f"result{i}")
        outputs.append(result)
        ops.extend(
            [
                {0: 7, 2: [result], 4: 6, 5: {0: 2, 1: 1, 2: {0: i}}},
                {
                    0: 2,
                    1: [port("input")],
                    2: [port(f"copy{i}", 4 if wrong_size else 8)],
                },
                {
                    0: 3,
                    1: [port(f"copy{i}")],
                    2: [result],
                    4: 2,
                    5: {0: "other" if missing else name, 1: i, 2: pack("IHH", 2, 0, 1)},
                },
                {0: 8, 4: 0},
            ]
        )
    final = port("output", 16)
    ops.append({0: 0, 1: outputs, 2: [final], 4: 1, 5: {0: pack("II", 1, axis)}})
    return container(
        b"HMMS",
        {
            1: [{0: len(data), 1: i * len(data), 4: f"child{i}"} for i in range(2)],
            2: [{0: "xh2", 1: i} for i in range(2)],
            3: [port("input")],
            4: [final],
            5: ops,
            0: pack("Q", len(data) * 2) + data * 2,
        },
    )


class ExecutableTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.hmm"

    def test_nested_and_export(self):
        data = gguf(program(), multi(model=execution_graph()))
        self.path.write_bytes(data)
        dest = self.path.parent / "elf"
        result = inspect_file(self.path, full=True, hashes=True, export=dest)
        self.assertIsNone(result["prefill.hmm"]["schedule"])
        sched = result["decoder.hmm"]["schedule"]
        self.assertEqual(
            sched["counts"], dict(begin=2, copy=2, launch=2, end=2, merge=1)
        )
        self.assertEqual(sched["launches"][1]["child"], "child1")
        self.assertEqual(len(list(graphs(result))), 4)
        for _, _, g in graphs(result):
            check(g["layout"])
            elf = g["elf"]
            raw = (dest / elf["export"]).read_bytes()
            self.assertEqual(elf["entry_file_offset"], elf["file_offset"] + 312)
            self.assertEqual(elf["upload_sha256"], hashlib.sha256(bytes(8)).hexdigest())
            self.assertEqual(
                raw, data[elf["file_offset"] : elf["file_offset"] + elf["bytes"]]
            )
            self.assertEqual(sum(r["bytes"] for r in elf["ranges"]), len(raw))
        with self.assertRaises(FileExistsError):
            inspect_file(self.path, export=dest)
        self.assertEqual(list(inspect_file(self.path, "decoder.hmm")), ["decoder.hmm"])

    def test_wrong_schedule(self):
        for case in (dict(axis=1), dict(missing=True), dict(wrong_size=True)):
            with self.subTest(case=case):
                self.path.write_bytes(program(**case))
                with self.assertRaisesRegex(ValueError, "HMMS"):
                    inspect_file(self.path)

    def test_load_extent(self):
        data = bytearray(execution_graph())
        start = data.index(b"\x7fELF")
        struct.pack_into("<Q", data, start + 64 + 40, 16)
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "LOAD differs"):
            inspect_file(self.path)

    def test_table_round_trip(self):
        data = execution_graph()
        self.path.write_bytes(data)
        elf = inspect_file(self.path, full=True)[self.path.name]["elf"]
        self.assertEqual(elf["reencoded_bytes"], 64 + 56 + 3 * 64)
        elf["sections"][1]["flags"] ^= 1
        with self.assertRaisesRegex(ValueError, "round trip"):
            verify_tables(data, elf)

    def test_unassigned_bytes(self):
        data = execution_graph()
        shifted = data[:8] + b"extra" + data[8:]
        shifted = pack("I", struct.unpack_from("<I", data)[0] + 5) + shifted[4:]
        self.path.write_bytes(shifted)
        info = inspect_file(self.path)[self.path.name]["layout"]
        self.assertEqual(info["bytes_by_kind"]["unassigned"], 5)
        with self.assertRaisesRegex(ValueError, "coverage"):
            list(inventory([self.path]))

    def test_missing_member_and_truncation(self):
        self.path.write_bytes(gguf(execution_graph()))
        with self.assertRaisesRegex(ValueError, "Missing"):
            inspect_file(self.path, "absent.hmm")
        self.path.write_bytes(execution_graph()[:-2])
        with self.assertRaises(ValueError):
            inspect_file(self.path)

    def test_unreferenced_table(self):
        outer = multi(model=execution_graph())
        blob = pack("4HII", 8, 8, 0, 4, 8, 0)
        data = outer + blob
        report = layout(_Reader(data, 0, len(data)))
        self.assertEqual(report["bytes_by_kind"]["unreferenced_table"], 16)
        self.assertEqual(report["ranges"][0]["offset"], len(outer))

    def test_function_offsets(self):
        sections = [
            dict(type=0),
            dict(type=1, flags=6, address=0x40000, offset=24, bytes=32),
            dict(type=2, link=3, stride=24, bytes=24, offset=0, info=0),
            dict(type=3),
        ]

        def symbols(addr):
            data = bytes(8) + pack("IBBHQQ", 1, 18, 0, 1, addr, 16) + bytes(32)
            return _symbols(
                _Reader(data, 8, 56), sections, lambda i: b"\0_start\0", True
            )

        valid = symbols(0x40004)
        self.assertEqual(valid["function_coverage"][0]["function_bytes"], 16)
        self.assertEqual(
            valid["function_coverage"][0]["unattributed"],
            [dict(file_offset=32, bytes=4), dict(file_offset=52, bytes=12)],
        )
        self.assertEqual(valid["named_entries"][0]["file_offset"], 36)
        with self.assertRaisesRegex(ValueError, "outside section"):
            symbols(0x40011)

    def test_cache_slices(self):
        whole = dict(dtype="INT8", shape=[1, 2, 262144, 256])
        parts = [
            dict(dtype="INT8", shape=[1, 1, 262144, 256], origin=[0, i, 0, 0])
            for i in (0, 1)
        ]
        _partition(parts, whole, 1)
        with self.assertRaisesRegex(ValueError, "origin"):
            _partition(parts[::-1], whole, 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _partition(parts, dict(whole, shape=[1, 3, 262144, 256]), 1)

    def test_recorded_images(self):
        base = Path(__file__).resolve().parents[1] / "conversion" / "baselines" / "m50"

        def read(name):
            return [
                json.loads(line)
                for line in (base / (name + ".jsonl"))
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        rows = read("local") + read("sathex")
        self.assertEqual(len(rows), 51)
        images = {row["elf_sha256"]: row for row in rows}
        self.assertEqual(len(images), 51)
        for row in rows:
            self.assertEqual(row["entry"], 0x40000)
            self.assertEqual(
                row["reencoded_bytes"],
                64
                + 56 * len(row["program_types"])
                + 64 * len(row["sections"])
                + 24 * row["symbols"],
            )
            self.assertLessEqual(row["function_bytes"], row["upload_bytes"])
            self.assertEqual(row["upload_offset"], row["elf_offset"] + 4096)
            self.assertEqual(
                row["weight_count"], row["weight_names"].get("cumulative", 0)
            )
            if row["child"]:
                self.assertEqual(row["schedule"]["operations"], 303)
                self.assertEqual(row["schedule"]["merge_axes"], [2] + [1] * 120)
            if row["extensions"]:
                self.assertEqual(
                    row["extensions"][0]["elf_bytes"], row["elf_bytes"] - 1
                )
        checked = read("readelf")
        self.assertEqual(len(checked), 29)
        self.assertEqual(len({item["elf_sha256"] for item in checked}), 29)
        self.assertEqual(sum(r["symbols"] for r in checked), 3715)
        self.assertEqual(sum(r["weight_count"] for r in rows), 54461)
        self.assertEqual(sum(r["external_count"] for r in rows), 21002)
        self.assertEqual(sum(bool(r["child"]) for r in rows), 4)
        live = read("upload")
        self.assertEqual(len(live), 4)
        self.assertEqual(sum(x.get("identity_elements", 0) for x in live), 2048**2)
        for x in live:
            row = next(
                r for r in rows if r["file"] == x["file"] and r["member"] == x["member"]
            )
            self.assertEqual(x["upload_sha256"], row["upload_sha256"])
            self.assertEqual(x["bytes"], row["upload_bytes"])
        for row in checked:
            actual = images[row["elf_sha256"]]
            for field in ("file", "member", "child", "symbols", "upload_sha256"):
                self.assertEqual(actual[field], row[field])
