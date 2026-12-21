"""Tiny synthetic XH2 metadata fixtures, independent of vendor tools and models."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from conversion.rea_inventory import inventory
from inference.hmm import compare_reference, inspect_model
from inference.houmo_gguf import HoumoGGUF


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def container(magic, root):
    # Encode test tables with one eight-byte slot per field. Byte strings are
    # already serialized vectors, lists are vectors of relative table pointers.
    data = bytearray(pack("I4s", 0, magic))

    def link(pos, value):
        if isinstance(value, dict):
            count = max(value) + 1
            vt_size = 4 + count * 2
            data.extend(pack("HH", vt_size, 4 + count * 8))
            for i in range(count):
                data.extend(pack("H", 4 + 8 * i if i in value else 0))
            table = len(data)
            struct.pack_into("<I", data, pos, table - pos)
            data.extend(pack("I", vt_size) + bytes(count * 8))
            for field, child in value.items():
                link(table + 4 + 8 * field, child)
        elif isinstance(value, int):
            struct.pack_into("<Q", data, pos, value)
        else:
            struct.pack_into("<I", data, pos, len(data) - pos)
            if isinstance(value, list):
                start = len(data) + 4
                data.extend(pack("I", len(value)) + bytes(len(value) * 4))
                for i, child in enumerate(value):
                    link(start + 4 * i, child)
            elif isinstance(value, str):
                data.extend(pack("I", len(value)) + value.encode() + bytes(1))
            else:
                data.extend(value)

    link(0, root)
    return bytes(data)


def tensor(memory=0, dtype=4098):
    return {
        0: 5,
        1: dtype,
        2: "x",
        3: pack("IQ", 1, 8),
        4: 16,
        5: pack("IQ", 1, 2),
        6: pack("IQ", 1, 128),
        8: memory,
    }


def graph(offset=0, dtype=4098):
    return container(
        b"HMM0",
        {
            1: "tiny",
            3: [{0: pack("I", 65) + bytes(65)}],
            4: [{1: [{0: 8, 1: offset}], 2: 3}],
            5: pack("IQQQ", 1, 0, 256, 0),
            6: [tensor(dtype=dtype)],
            7: [tensor()],
            9: {0: 2, 1: 1, 2: 1, 8: 1},
            10: [{0: "target", 1: 1, 2: "xh2"}],
            11: pack("Q", 8) + bytes(8) if offset == 0 else pack("Q", 0),
        },
    )


def multi(overlap=False):
    model = graph()
    return container(
        b"HMMS",
        {
            0: pack("Q", 2 * len(model)) + model * 2,
            1: [
                {0: len(model), 4: "a"},
                {0: len(model), 1: 0 if overlap else len(model), 4: "b"},
            ],
            2: [{0: "xh2"}, {0: "xh2", 1: 1}],
            3: [{0: tensor(0xFFFFFFFF), 1: 0xFFFFFFFF}],
            4: [{0: tensor(), 1: 1}],
        },
    )


def gguf(model):
    def string(s):
        return pack("Q", len(s)) + s

    header = pack("4sIQQ", b"GGUF", 3, 1, 1)
    header += (
        string(b"hmm.info")
        + pack("I", 8)
        + string(b'{"target":"xh2","device_num":2,"batch":1}')
    )
    header += string(b"decoder.hmm") + pack("IQIQ", 1, len(model), 24, 0)
    return header + bytes(-len(header) % 32) + model


class ModelTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model"

    def test_metadata(self):
        self.path.write_bytes(graph())
        result = inspect_model(self.path)
        self.assertEqual(result["info"]["pack_inout"], "true")
        self.assertEqual(result["input"][0]["shape"], [8])
        self.assertEqual(result["output"][0]["dtype"], "FLOAT16")
        self.assertEqual(
            result["mem_usage"],
            dict(inout=[16, 16], kernel=128, workspace=[256], weights=8, total=424),
        )
        compare_reference(result, {"graph": {"mem_usage": result["mem_usage"]}})
        with self.assertRaises(ValueError):
            compare_reference(result, {"input": []})

    def test_shared(self):
        self.path.write_bytes(graph(offset=2**64 - 1))
        result = inspect_model(self.path)
        self.assertEqual(result["stored_weight_bytes"], 0)
        self.assertEqual(result["mem_usage"]["weights"], 8)

    def test_multi(self):
        self.path.write_bytes(gguf(multi()))
        result = inspect_model(self.path, "decoder.hmm")
        self.assertEqual(inspect_model(self.path), {"decoder.hmm": result})
        self.assertEqual(list(result["models"]), ["a", "b"])
        self.assertEqual(result["devices"][1]["id"], 1)
        self.assertEqual(result["input"][0]["info"]["mem_type"], "HOST")
        self.assertEqual(result["output"][0]["dev_type"], "DEV1")
        self.assertNotIn("mem_offset", result["output"][0]["info"])
        reference = {
            "input": [dict(result["input"][0], void_ptr=123, attrs={})],
            "models": {
                name: {"info": model["info"]}
                for name, model in result["models"].items()
            },
        }
        compare_reference(result, reference)
        reference["input"][0]["dev_type"] = "DEV0"
        with self.assertRaisesRegex(ValueError, "HMMS input"):
            compare_reference(result, reference)
        with self.assertRaisesRegex(ValueError, "single-device"):
            HoumoGGUF(self.path)
        with self.assertRaises(ValueError):
            inspect_model(self.path, "prefill.hmm")

    def test_inconsistent_data(self):
        for data in (
            graph()[:-1],
            graph(dtype=77),
            graph(offset=3),
            multi(True),
            gguf(multi()[:-1]),
            bytes(8),
            pack("I4s", 99, b"HMM0"),
        ):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                inspect_model(self.path)

    def test_inventory(self):
        report = dict(
            operation="inspect_elf_dependencies",
            subject={"name": "tool"},
            normalized_result=dict(
                artifact=dict(path="/private/bin/tool", bytes=1, sha256="abc"),
                coverage=dict(status="complete"),
                issues=[],
                architecture="arm64",
                needed=[dict(name="dep")],
            ),
        )
        path = self.path.with_suffix(".elf.json")
        path.write_text(json.dumps(report))
        result = inventory(path.parent)
        self.assertEqual(result["bin/tool"]["needed"], ["dep"])
        self.assertNotIn("private", json.dumps(result))
        report["normalized_result"]["issues"].append("partial")
        path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            inventory(path.parent)
