"""Package generated XH2 kernels for this project's HMM0 loader."""

import argparse
from math import prod
from pathlib import Path
import struct

from inference.xh2_vector import OPS, compile_matmul, compile_vector

_EMPTY_WEIGHTS = object()


def _elf(image, code_size=None, functions=()):
    """One executable LOAD with contiguous functions and a shared string table."""
    names = b"\0kernel_entry\0.strtab\0.symtab\0"
    entries = [(0, 1)]
    for start, name in functions:
        if start % 4 or start <= entries[-1][0] or start >= (code_size or len(image)):
            raise ValueError("Invalid function offset")
        entries.append((start, len(names)))
        names += name.encode("ascii") + b"\0"
    base = 0x40000
    offset = 4096
    size = len(image)
    strings = offset + size
    symbols = (strings + len(names) + 7) & ~7
    table_size = 24 * (1 + len(entries))
    sections = symbols + table_size
    buf = bytearray(sections + 4 * 64)
    struct.pack_into(
        "<16sHHIQQQIHHHHHH",
        buf,
        0,
        b"\x7fELF\x02\x01\x01",
        2,
        259,
        1,
        base,
        64,
        sections,
        0,
        64,
        56,
        1,
        64,
        4,
        2,
    )
    struct.pack_into("<IIQQQQQQ", buf, 64, 1, 5, offset, base, base, size, size, 4096)
    buf[offset:strings] = image
    buf[strings : strings + len(names)] = names
    ends = [off for off, _ in entries[1:]] + [code_size or size]
    for i, (start, name) in enumerate(entries):
        struct.pack_into(
            "<IBBHQQ",
            buf,
            symbols + 24 * (i + 1),
            name,
            0x12,
            0,
            1,
            base + start,
            ends[i] - start,
        )
    for i, row in enumerate(
        [
            (1, 1, 6, base, offset, size, 0, 0, 4, 0),
            (names.index(b".strtab"), 3, 0, 0, strings, len(names), 0, 0, 1, 0),
            (names.index(b".symtab"), 2, 0, 0, symbols, table_size, 2, 1, 8, 24),
        ],
        1,
    ):
        struct.pack_into("<II4QIIQQ", buf, sections + 64 * i, *row)
    return bytes(buf)


def _serialize(root):
    """Forward writer for this fixed graph. Keep all scalar slots 8-byte aligned."""
    buf = bytearray(b"\0\0\0\0HMM0")

    def align(extra=0):
        buf.extend(bytes(-(len(buf) + extra) % 8))

    def write(value):
        if isinstance(value, dict):
            n = max(value) + 1
            vt = len(buf)
            offsets = [8 + 8 * i if i in value else 0 for i in range(n)]
            buf.extend(struct.pack(f"<{n + 2}H", 4 + 2 * n, 8 + 8 * n, *offsets))
            align()
            start = len(buf)
            buf.extend(struct.pack("<i4x", start - vt) + bytes(8 * n))
            for i, child in value.items():
                pos = start + offsets[i]
                if isinstance(child, int):
                    struct.pack_into("<Q", buf, pos, child)
                else:
                    dest = write(child)
                    struct.pack_into(
                        "<Q" if child is _EMPTY_WEIGHTS else "<I", buf, pos, dest - pos
                    )
            return start
        if isinstance(value, list):
            align()
            start = len(buf)
            buf.extend(struct.pack("<I", len(value)) + bytes(4 * len(value)))
            for i, child in enumerate(value):
                pos = start + 4 + i * 4
                dest = write(child)
                struct.pack_into("<I", buf, pos, dest - pos)
            return start
        if value is _EMPTY_WEIGHTS:
            # HMM weight payloads have a 64-bit length and relative offset.
            align()
            buf.extend(bytes(8))
            return len(buf) - 8
        align(4)
        start = len(buf)
        if isinstance(value, str):
            raw = value.encode()
            buf.extend(struct.pack("<I", len(raw)) + raw + b"\0")
        else:
            buf.extend(value)
        align()
        return start

    dest = write(root)
    struct.pack_into("<I", buf, 0, dest)
    return bytes(buf)


def dims(vals):
    return struct.pack(f"<I{len(vals)}Q", len(vals), *vals)


def _tensor(name, shape, step):
    strides = [4 * step * prod(shape[i + 1 :]) for i in range(len(shape))]
    return {
        0: 5,
        1: 8192,
        2: name,
        3: dims(shape),
        4: prod(shape) * 4 * step,
        5: dims(strides),
        6: dims([1] * len(shape)),
        8: 0,
    }


def build(op, *dims, strides=(1, 1, 1)):
    if op == "matmul":
        if (
            len(dims) != 3
            or strides != (1, 1, 1)
            or any(type(x) is not int for x in strides)
        ):
            raise ValueError("Expected M K N with contiguous matrices")
        m, k, n = dims
        image = compile_matmul(m, k, n)
        shapes = ((m, k), (k, n), (m, n))
    else:
        if len(dims) != 1:
            raise ValueError("Expected a vector length")
        image = compile_vector(op, dims[0], strides=strides)
        shapes = (dims,) * 3
    a, b, y = (
        _tensor(name, shape, step)
        for name, shape, step in zip("aby", shapes, strides, strict=True)
    )
    return package("m52_" + op, image, a, b, y)


def package(
    name, image, a, b, y, *, cores=1, workspace=0, code_size=None, functions=()
):
    return package_io(
        name,
        image,
        [a, b],
        [y],
        cores=cores,
        workspace=workspace,
        code_size=code_size,
        functions=functions,
    )


def package_io(
    name, image, inputs, outputs, *, cores=1, workspace=0, code_size=None, functions=()
):
    if not inputs or not outputs or max(len(inputs), len(outputs)) > 4096:
        raise ValueError("Expected 1..4096 inputs and outputs")
    elf = _elf(image, code_size, functions)
    return _serialize(
        {
            1: name,
            3: [
                {
                    0: struct.pack("<I", len(elf)) + elf,
                    1: [{0: len(image), 4: "kernel_entry"}],
                    2: 1,
                    3: "kernel_entry",
                }
            ],
            4: [],
            5: struct.pack("<IQQII", 1, 0, workspace, 0, 100000 + len(inputs)),
            6: inputs,
            7: outputs,
            8: [],
            9: {0: len(inputs) + len(outputs) + 1, 1: cores, 2: 16},
            10: [{0: "target", 1: 1, 2: "xh2"}],
            11: _EMPTY_WEIGHTS,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=[*OPS, "matmul"])
    parser.add_argument("dims", type=int, nargs="+")
    parser.add_argument("--strides", type=int, nargs=3, default=(1, 1, 1))
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = build(args.op, *args.dims, strides=tuple(args.strides))
        with args.output.open("xb") as f:
            f.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
