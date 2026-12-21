"""Tiny synthetic XH2 metadata fixtures, independent of vendor tools and models."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from conversion.rea_inventory import inventory
from inference.hmm import compare_reference, inspect_model
from inference.hmm_execution import compare_mlir, inspect_execution
from inference.hmm_weights import compare_list, map_weights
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


def graph(
    offset=0,
    dtype=4098,
    *,
    segments=None,
    name="tiny",
    omit_zero=False,
    inputs=None,
    outputs=None,
    attrs=None,
):
    if segments is None:
        segments = [(1, offset, bytes(8) if offset == 0 else b"")]
    weights = b"".join(data for _, _, data in segments)
    descriptors = []
    for tag, pos, _ in segments:
        part = {0: 8, 1: pos, 2: tag}
        if omit_zero and pos == 0:
            del part[1]
            part.update({3: 64, 4: "200001"})
        descriptors.append({1: [part], 2: 3})
    return container(
        b"HMM0",
        {
            1: name,
            3: [{0: pack("I", 65) + bytes(65)}],
            4: descriptors,
            5: pack("IQQQ", 1, 0, 256, 0),
            6: inputs or [tensor(dtype=dtype)],
            7: outputs or [tensor()],
            8: [],
            9: {0: 2, 1: 1, 2: 1, 8: 1},
            10: [{0: "target", 1: 1, 2: "xh2"}]
            + [{0: key, 1: 1, 2: value} for key, value in (attrs or {}).items()],
            11: pack("Q", len(weights)) + weights,
        },
    )


def multi(overlap=False, *, model=None, phase="", inputs=None, outputs=None):
    model = model or graph()
    return container(
        b"HMMS",
        {
            1: [
                {0: len(model), 4: f"m_{phase}_a"},
                {0: len(model), 1: 0 if overlap else len(model), 4: f"m_{phase}_b"},
            ],
            2: [{0: "xh2"}, {0: "xh2", 1: 1}],
            3: [{0: t, 1: 0xFFFFFFFF} for t in inputs or [tensor(0xFFFFFFFF)]],
            4: [{0: t, 1: 1} for t in outputs or [tensor()]],
            0: pack("Q", 2 * len(model)) + model * 2,
        },
    )


def gguf(model, prefill=None, suffix=""):
    def string(s):
        return pack("Q", len(s)) + s

    header = pack("4sIQQ", b"GGUF", 3, 1 if prefill is None else 2, 1)
    header += (
        string(b"hmm.info")
        + pack("I", 8)
        + string(b'{"target":"xh2","device_num":2,"batch":1}')
    )
    payload = b""
    for name, data in (("decoder", model), ("prefill", prefill)):
        if data is not None:
            header += string(f"{name}{suffix}.hmm".encode()) + pack(
                "IQIQ", 1, len(data), 24, len(payload)
            )
            payload += data + bytes(-len(data) % 32)
    return header + bytes(-len(header) % 32) + payload


def execution_graph(
    *, entry=0x40000, space=100001, label="Buffer200000", external=False
):
    names = b"\0kernel_entry\0.shstrtab\0"
    header = pack(
        "16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01",
        2,
        259,
        1,
        entry,
        64,
        120,
        0,
        64,
        56,
        1,
        64,
        3,
        2,
    )
    program = pack("IIQQQQQQ", 1, 5, 312, 0x40000, 0, 8, 8, 8)
    code = pack("IIQQQQIIQQ", 1, 1, 6, 0x40000, 312, 8, 0, 0, 8, 0)
    strings = pack("IIQQQQIIQQ", 14, 3, 0, 0, 320, len(names), 0, 0, 1, 0)
    elf = header + program + bytes(64) + code + strings + bytes(8) + names
    part = {0: 8, 1: 2**64 - 1 if external else 0, 2: 42, 4: label}
    payload = b"" if external else b"12345678"
    return container(
        b"HMM0",
        {
            1: "tiny",
            3: [
                {
                    0: pack("I", len(elf)) + elf,
                    1: [{0: 40, 4: "kernel_entry"}],
                    2: 1,
                    3: "kernel",
                }
            ],
            4: [{1: [part], 2: 3}],
            5: pack("IQQII", 1, 0, 256, 0, space),
            6: [tensor()],
            7: [tensor() | {2: "y"}],
            9: {0: 3, 1: 2, 2: 16},
            10: [{0: "target", 1: 1, 2: "xh2"}],
            11: pack("Q", len(payload)) + payload,
        },
    )


class ExecutionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fixture"

    def test_container_offsets(self):
        data = gguf(execution_graph(external=True), execution_graph())
        self.path.write_bytes(data)
        pre = inspect_execution(self.path, "prefill.hmm")
        self.assertEqual(data[pre["kernel"]["file_offset"] :][:4], b"\x7fELF")
        self.assertEqual(pre["kernel"]["section_bytes"], 8)
        self.assertEqual(pre["kernel"]["descriptor_value"], 40)
        self.assertEqual(data[pre["weights"][0]["file_offset"] :][:8], b"12345678")
        dec = inspect_execution(self.path, "decoder.hmm")
        self.assertIsNone(dec["weights"][0]["file_offset"])
        self.assertEqual(dec["external_count"], 1)
        with self.assertRaises(ValueError):
            inspect_execution(self.path)

    def test_nested(self):
        self.path.write_bytes(multi(model=execution_graph()))
        models = inspect_execution(self.path, summary=True)["models"]
        self.assertEqual(len(models), 2)
        a, b = models.values()
        self.assertNotIn("weights", a)
        self.assertGreater(b["kernel"]["file_offset"], a["kernel"]["file_offset"])

    def test_layout_errors(self):
        for options in [dict(space=42), dict(entry=0x40008), dict(label="200002")]:
            with self.subTest(options=options):
                self.path.write_bytes(execution_graph(**options))
                with self.assertRaises(ValueError):
                    inspect_execution(self.path)
        data = bytearray(execution_graph())
        struct.pack_into("<Q", data, data.index(b"\x7fELF") + 40, 400)
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Out of range"):
            inspect_execution(self.path)

    def test_signature(self):
        self.path.write_bytes(execution_graph())
        result = inspect_execution(self.path)
        signature = (
            'func.func @tiny(%arg0: tensor<8xf16, #hmcc<ti space=100000>> {hmcc.name = "x"}, '
            '%arg1: tensor<256xi8, #hmcc<ti space=100001>> {hmcc.name = "temp buffer"}) -> '
            '(tensor<8xf16, #hmcc<ti space=100002>> {hmcc.name = "y"})'
        )
        compare_mlir(result, signature)
        for wrong in ("256xi8", "100002", '"y"', "@tiny"):
            with self.assertRaises(ValueError):
                compare_mlir(result, signature.replace(wrong, "wrong"))


class WeightTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pre, self.dec, self.small, self.full = [
            Path(directory.name) / name for name in ("pre", "dec", "small", "full")
        ]
        self.pre.write_bytes(graph())
        self.dec.write_bytes(graph(segments=[(2, 0, b"abcdefgh"), (1, 8, bytes(8))]))

    def test_gguf_entries(self):
        for suffix in ("", "_mtp"):
            model = self.pre.with_name("package.gguf")
            model.write_bytes(
                gguf(self.dec.read_bytes(), self.pre.read_bytes(), suffix)
            )
            result = map_weights(model, mtp=bool(suffix))
            self.assertEqual(result["summary"]["shared_headers"], 1)
            with self.assertRaisesRegex(ValueError, "Missing prefill"):
                map_weights(model, mtp=not suffix)

    def test_round_trip(self):
        report = map_weights(self.pre, self.dec, strip=self.small, digest=True)
        self.assertEqual(report["summary"]["shareable_bytes"], 8)
        self.assertEqual(report["summary"]["external_headers"], 0)
        self.assertEqual(len(report["weights"][0]["sha256"]), 64)
        ref = {
            "weights": [
                {"hash": "0x2", "size": 8, "shared": False},
                {"hash": "0x1", "size": 8, "shared": True},
            ]
        }
        restored = map_weights(
            self.pre, self.small, original=self.dec, restore=self.full, reference=ref
        )
        self.assertEqual(restored["summary"]["external_headers"], 1)
        self.assertEqual(restored["weights"][1]["prefill_index"], 0)
        self.assertEqual(self.dec.read_bytes(), self.full.read_bytes())
        ref["weights"].reverse()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare_list(report, ref)
        with self.assertRaises(FileExistsError):
            map_weights(self.pre, self.dec, strip=self.pre)
        self.assertEqual(self.pre.read_bytes(), graph())

    def test_multi_round_trip(self):
        for path, phase in [(self.pre, "prefill"), (self.dec, "decode")]:
            path.write_bytes(multi(model=path.read_bytes(), phase=phase))
        map_weights(self.pre, self.dec, strip=self.small)
        report = map_weights(self.pre, self.small, original=self.dec, restore=self.full)
        self.assertEqual(self.small.stat().st_size, self.dec.stat().st_size - 16)
        self.assertEqual(
            report["models"]["m_decode_b"]["weights"][1]["prefill_index"], 0
        )
        self.assertEqual(self.full.read_bytes(), self.dec.read_bytes())

    def test_bad_references(self):
        map_weights(self.pre, self.dec, strip=self.small)
        self.pre.write_bytes(graph(segments=[(3, 0, bytes(8))]))
        with self.assertRaisesRegex(ValueError, "Missing prefill"):
            map_weights(self.pre, self.small, restore=self.full)
        self.pre.write_bytes(graph(segments=[(1, 0, bytes(8)), (1, 8, bytes(8))]))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            map_weights(self.pre, self.small, restore=self.full)
        self.pre.write_bytes(graph(segments=[(1, 0, b"tampered")]))
        with self.assertRaisesRegex(ValueError, "content differs"):
            map_weights(self.pre, self.dec, strip=self.full)
        with self.assertRaisesRegex(ValueError, "Original content"):
            map_weights(self.pre, self.small, original=self.dec, restore=self.full)
        self.assertFalse(self.full.exists())

    def test_non_contiguous(self):
        self.dec.write_bytes(graph(segments=[(2, 0, bytes(8)), (3, 0, bytes(8))]))
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            map_weights(self.pre, self.dec)

    def test_legacy_omitted_zero_offset(self):
        # Make the synthetic payload vector start on an eight-byte boundary.
        segments = [(1, 2**64 - 1, b""), (2, 0, b"abcdefgh")]
        padding = -len(graph(segments=segments, omit_zero=True)) % 8
        name = "tiny" + "x" * padding
        self.small.write_bytes(graph(segments=segments, name=name, omit_zero=True))
        map_weights(self.pre, self.small, restore=self.full)
        self.assertEqual(self.full.read_bytes()[-16:], bytes(8) + b"abcdefgh")
        map_weights(self.pre, self.small, original=self.full)

    def test_graph_roles(self):
        self.pre.write_bytes(graph(name="first_prefill"))
        self.dec.write_bytes(graph(name="other_decode"))
        with self.assertRaisesRegex(ValueError, "graph names"):
            map_weights(self.pre, self.dec)
        with self.assertRaisesRegex(ValueError, "roles"):
            map_weights(self.dec, self.pre)


class ModelTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model"

    def test_metadata(self):
        self.path.write_bytes(graph())
        result = inspect_model(self.path)
        self.assertEqual(result["info"]["pack_inout"], "true")
        compare_reference(result, {"quant_info": {}})
        with self.assertRaisesRegex(ValueError, "quant_info"):
            compare_reference(result, {"quant_info": {"unseen": 1}})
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
        self.assertEqual(list(result["models"]), ["m__a", "m__b"])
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
