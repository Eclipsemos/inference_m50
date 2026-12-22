"""Read XH2 HMM0 / HMMS metadata from a standalone file or Houmo GGUF.

Only the layouts described in docs/reports/runtime/formats.md are supported.
No SDK or device access. Offsets are relative to the current graph, including
inside a GGUF.
"""

import argparse
import json
import mmap
from pathlib import Path
import struct

if __package__:
    from .houmo_gguf import _directory
else:
    from houmo_gguf import _directory


_DTYPES = {2048: "INT8", 4096: "INT16", 4098: "FLOAT16", 8192: "INT32", 8194: "FLOAT32"}


class _Reader:
    """Bound each access to one FlatBuffers-style model, not the whole mapping."""

    def __init__(self, data, start, size):
        self.data, self.start, self.size = data, start, size
        if start < 0 or size < 8 or start + size > len(data):
            raise ValueError("Invalid HMM extent")
        self.magic = data[start + 4 : start + 8]

    def check(self, offset, length):
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError(f"Out of range: offset={offset}, bytes={length}")

    def number(self, pos, fmt="I"):
        self.check(pos, struct.calcsize("<" + fmt))
        return struct.unpack_from("<" + fmt, self.data, self.start + pos)[0]

    def pointer(self, pos, fmt="I"):
        delta = self.number(pos, fmt)
        if delta < struct.calcsize("<" + fmt):
            raise ValueError(f"Invalid relative pointer at {pos}")
        self.check(pos + delta, 4)
        return pos + delta

    def table(self, pos):
        return _Table(self, pos)

    def root(self):
        return self.table(self.pointer(0))

    def text(self, pos):
        n = self.number(pos)
        if n > 1 << 20:
            raise ValueError("Oversized HMM string")
        self.check(pos + 4, n + 1)
        start = self.start + pos + 4
        if self.data[start + n] != 0:
            raise ValueError("Missing string terminator")
        return self.data[start : start + n].decode("utf-8")

    def vector(self, pos, width, limit):
        n = self.number(pos)
        if n > limit:
            raise ValueError(f"Unsupported vector length {n} at {pos}")
        self.check(pos + 4, n * width)
        return range(pos + 4, pos + 4 + n * width, width)


class _Table:
    def __init__(self, reader, pos):
        self.r, self.pos = reader, pos
        self.vt = pos - reader.number(pos, "i")
        self.length = reader.number(self.vt, "H")
        self.size = reader.number(self.vt + 2, "H")
        if self.length < 4 or self.length % 2 or self.size < 4:
            raise ValueError(f"Invalid HMM table at {pos}")
        reader.check(self.vt, self.length)
        reader.check(pos, self.size)

    def _location(self, field, fmt, optional=False):
        index = 4 + 2 * field
        offset = self.r.number(self.vt + index, "H") if index < self.length else 0
        if not offset and optional:
            return None
        if offset < 4 or offset + struct.calcsize("<" + fmt) > self.size:
            raise ValueError(f"Missing or invalid field {field} at {self.pos}")
        return self.pos + offset

    def scalar(self, field, fmt="I", default=None):
        pos = self._location(field, fmt, default is not None)
        return default if pos is None else self.r.number(pos, fmt)

    def ref(self, field, fmt="I"):
        return self.r.pointer(self._location(field, fmt), fmt)

    def string(self, field):
        return self.r.text(self.ref(field))

    def tables(self, field, limit):
        return [
            self.r.table(self.r.pointer(p))
            for p in self.r.vector(self.ref(field), 4, limit)
        ]

    def dimensions(self, field):
        return [self.r.number(p, "Q") for p in self.r.vector(self.ref(field), 8, 16)]


def _tensor(t, *, external=False):
    dtype = t.scalar(1)
    memory = t.scalar(8, "i", 0)
    if (
        dtype not in _DTYPES
        or t.scalar(0, default=5) != 5
        or not (memory == 0 or (external and memory == -1))
    ):
        raise ValueError(f"Unsupported tensor layout or dtype for {t.string(2)}")
    shape, stride, block = (t.dimensions(i) for i in (3, 5, 6))
    if not shape or len(shape) != len(stride) or len(shape) != len(block):
        raise ValueError("Inconsistent tensor rank")
    return dict(
        name=t.string(2),
        dtype=_DTYPES[dtype],
        shape=shape,
        stride=stride,
        block_layout=block,
        format="FMT_ND",
        mem_type="HOST" if memory == -1 else "DEV0",
    )


_SHARED = (1 << 64) - 1


def _weights(root):
    """Return payload start, stored byte count and the ordered segment tables."""
    r = root.r
    payload = root.ref(11, "Q")
    stored = r.number(payload, "Q")
    r.check(payload + 8, stored)
    segments = []
    for group in root.tables(4, 65536):
        parts = group.tables(1, 1)
        if group.scalar(2) != 3 or len(parts) != 1:
            raise ValueError("Unsupported weight descriptor")
        part = parts[0]
        length = part.scalar(0, "Q")
        offset = part.scalar(1, "Q", 0)
        if offset != _SHARED and offset + length > stored:
            raise ValueError("Weight outside stored payload")
        segments.append(part)
    return payload + 8, stored, segments


def _graph(r):
    if r.magic != b"HMM0":
        raise ValueError("Expected HMM0 graph")
    root = r.root()
    info = {}
    for entry in root.tables(10, 128):
        key = entry.string(0)
        if key in info or entry.scalar(1, "B") != 1:
            raise ValueError("Duplicate or unsupported HMM attribute")
        info[key] = entry.string(2)
    if info.get("target") != "xh2":
        raise ValueError("Expected XH2 target")
    opts = r.table(root.ref(9))
    info.update(
        name=root.string(1),
        args_num=opts.scalar(0),
        core_num=opts.scalar(1),
        tile_num=opts.scalar(2),
        batch_num=opts.scalar(7, default=1),
        pack_inout="true" if opts.scalar(8, "B", 0) else "false",
    )
    inputs, outputs = (root.tables(i, 4096) for i in (6, 7))
    sizes = [x.scalar(4, "Q") for x in inputs + outputs]
    workspace = [r.number(p + 8, "Q") for p in r.vector(root.ref(5), 24, 1)]
    kernels = root.tables(3, 1)
    if len(kernels) != 1:
        raise ValueError("Expected one kernel")
    code = kernels[0].ref(0)
    length = r.number(code)
    r.check(code + 4, length)
    kernel = (length + 63) // 64 * 64
    # A stripped decoder can reference shared weights absent from its own payload.
    _, stored, parts = _weights(root)
    weights = sum(part.scalar(0, "Q") for part in parts)
    memory = dict(
        weights=weights,
        kernel=kernel,
        workspace=workspace,
        inout=sizes,
        total=weights + kernel + sum(workspace) + sum(sizes),
    )
    result = dict(
        info=info,
        input=[_tensor(t) for t in inputs],
        output=[_tensor(t) for t in outputs],
        mem_usage=memory,
        stored_weight_bytes=stored,
    )
    if root._location(8, "I", True) is not None and r.number(root.ref(8)) == 0:
        result["quant_info"] = {}
    return result


def _external(wrapper):
    tensor = wrapper.r.table(wrapper.ref(0))
    info = _tensor(tensor, external=True)
    if info["mem_type"] == "HOST":
        info["mem_offset"] = tensor.scalar(10, "Q", 0)
    device = wrapper.scalar(1, "i", 0)
    return dict(dev_type="HOST" if device == -1 else f"DEV{device}", info=info)


def _multi(r):
    root = r.root()
    payload = root.ref(0, "Q")
    size = r.number(payload, "Q")
    payload += 8
    r.check(payload, size)
    devices = [
        dict(target=d.string(0), id=d.scalar(1, default=0)) for d in root.tables(2, 64)
    ]
    if (
        not devices
        or any(d["target"] != "xh2" for d in devices)
        or len({d["id"] for d in devices}) != len(devices)
    ):
        raise ValueError("Invalid HMMS device list")
    models = {}
    spans = []
    for entry in root.tables(1, 64):
        length, start = entry.scalar(0, "Q"), entry.scalar(1, "Q", 0)
        name = entry.string(4)
        if not name or name in models or start + length > size or not length:
            raise ValueError("Invalid HMMS submodel")
        spans.append((start, start + length))
        nested = _Reader(r.data, r.start + payload + start, length)
        models[name] = dict(offset=payload + start, size=length, **_graph(nested))
    spans.sort()
    if not models or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Missing or overlapping HMMS submodels")
    return dict(
        devices=devices,
        models=models,
        input=[_external(x) for x in root.tables(3, 4096)],
        output=[_external(x) for x in root.tables(4, 4096)],
    )


def inspect_model(path, entry=None):
    """Return JSON-compatible metadata for a raw file, GGUF member or whole GGUF."""
    with Path(path).open("rb") as source:
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:

            def parse(start, size):
                reader = _Reader(data, start, size)
                if reader.magic == b"HMMS":
                    return _multi(reader)
                return _graph(reader)

            if data[:4] != b"GGUF":
                if entry:
                    raise ValueError("--entry requires a GGUF")
                return parse(0, len(data))
            _, directory = _directory(data, inspection=True)
            names = [n for n in directory if n.endswith((".hmm", ".hmms"))]
            if entry is not None:
                if entry not in names:
                    raise ValueError(f"Missing HMM entry {entry}")
                return parse(*directory[entry])
            if not names:
                raise ValueError("No HMM entries")
            return {n: parse(*directory[n]) for n in names}


def compare_reference(result, reference):
    """Compare the selected readhmm sections, excluding transient HMMS pointers."""
    if not isinstance(reference, dict):
        raise ValueError("Expected a reference JSON object")
    reference = reference.get("graph", reference)
    if not reference or not isinstance(reference, dict):
        raise ValueError("Empty or invalid reference")
    if "models" in result:
        expected = reference.get("models", {})
        if not isinstance(expected, dict) or expected.keys() != result["models"].keys():
            raise ValueError("HMMS submodel names differ")
        if reference.get("info", {}) or set(reference) - {
            "info",
            "models",
            "input",
            "output",
        }:
            raise ValueError("Unsupported HMMS reference sections")
        for name, child in result["models"].items():
            compare_reference(child, expected[name])
        for key in ("input", "output"):
            if key in reference:
                if not isinstance(reference[key], list) or not all(
                    isinstance(t, dict) for t in reference[key]
                ):
                    raise ValueError(f"Invalid HMMS {key}")
                tensors = [
                    {k: t.get(k) for k in ("info", "dev_type")} for t in reference[key]
                ]
                if tensors != result[key]:
                    raise ValueError(f"HMMS {key} differs")
        return
    for key, value in reference.items():
        if (
            key not in ("info", "input", "output", "mem_usage", "quant_info")
            or key not in result
        ):
            raise ValueError(f"Unexpected reference section {key}, check --entry")
        if result[key] != value:
            raise ValueError(f"Reference mismatch in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--entry", help="GGUF member such as decoder.hmm")
    parser.add_argument(
        "--compare", type=Path, help="Check against a saved readhmm JSON"
    )
    args = parser.parse_args()
    try:
        result = inspect_model(args.path, args.entry)
        if args.compare:
            reference = json.loads(args.compare.read_bytes())
            compare_reference(result, reference)
            result = {"match": True, "reference": args.compare.name}
    except (OSError, ValueError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
