"""Inspect XH2 graph arguments, workspace, weight spaces and embedded ELF metadata."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import struct

if __package__:
    from .hmm import _Reader, _graph
    from .hmm_weights import _children, _member, _open, _segments
else:
    from hmm import _Reader, _graph
    from hmm_weights import _children, _member, _open, _segments


def _elf(r, name):
    """Check all offsets relative to the kernel payload, never the whole HMM."""

    def unpack(fmt, pos):
        r.check(pos, struct.calcsize("<" + fmt))
        return struct.unpack_from("<" + fmt, r.data, r.start + pos)

    ident, kind, machine, version, entry, ph, sh, _, ehsize, ps, np, ss, ns, strings = (
        unpack("16sHHIQQQIHHHHHH", 0)
    )
    if (
        ident[:7] != b"\x7fELF\x02\x01\x01"
        or (kind, machine, version, ehsize, ps, ss) != (2, 259, 1, 64, 56, 64)
        or not 0 < np <= 64
        or not 0 < strings < ns <= 256
    ):
        raise ValueError("Unsupported XH2 ELF header")
    sections = [unpack("IIQQQQIIQQ", sh + i * ss) for i in range(ns)]
    names = sections[strings]
    if names[1] != 3 or names[5] > 1 << 20:
        raise ValueError("Invalid ELF section name table")
    r.check(names[4], names[5])
    start = r.start + names[4]
    table = r.data[start : start + names[5]]
    matches = []
    for sec in sections:
        if sec[1] != 8:
            r.check(sec[4], sec[5])
        end = table.find(b"\0", sec[0])
        if end < 0:
            raise ValueError("Invalid ELF section name")
        if table[sec[0] : end] == name.encode():
            matches.append(sec)
    if len(matches) != 1:
        raise ValueError("Kernel entry section missing or ambiguous")
    _, typ, flags, addr, off, size, *_ = matches[0]
    if typ != 1 or not flags & 4 or not addr <= entry < addr + size:
        raise ValueError("Kernel entry outside executable section")
    segments = []
    for i in range(np):
        typ, flags, offset, virt, _, length, mem, _ = unpack("IIQQQQQQ", ph + i * ps)
        r.check(offset, length)
        if (
            typ == 1
            and flags & 1
            and length <= mem
            and offset <= off
            and off + size <= offset + length
            and off - offset == addr - virt
        ):
            segments.append(i)
    if len(segments) != 1:
        raise ValueError("Expected one matching executable LOAD segment")
    return dict(
        machine=machine,
        entry=entry,
        section=name,
        section_offset=off,
        section_bytes=size,
        load_index=segments[0],
    )


def describe(r, summary=False):
    graph = _graph(r)
    root = r.root()
    meta = graph["info"]
    kernel = root.tables(3, 1)[0]
    parts = kernel.tables(1, 1)
    if len(parts) != 1 or kernel.scalar(2) != 1:
        raise ValueError("Expected one kernel entry descriptor")
    code = kernel.ref(0)
    length = r.number(code)
    payload = _Reader(r.data, r.start + code + 4, length)
    elf = _elf(payload, parts[0].string(4))
    elf.update(
        name=kernel.string(3),
        file_offset=payload.start,
        bytes=length,
        aligned_bytes=graph["mem_usage"]["kernel"],
        descriptor_value=parts[0].scalar(0, "Q"),
    )

    inputs = graph["input"]
    outputs = graph["output"]
    spaces = list(r.vector(root.ref(5), 24, 1))
    if len(spaces) != 1 or meta["args_num"] != len(inputs) + 1 + len(outputs):
        raise ValueError("Unsupported argument count or workspace layout")
    p = spaces[0]
    workspace = dict(space=r.number(p + 20), size=r.number(p + 8, "Q"))
    if workspace["space"] != 100000 + len(inputs):
        raise ValueError("Unexpected workspace space number")
    args = []
    sizes = iter(graph["mem_usage"]["inout"])
    for role, items in (
        ("input", inputs),
        ("workspace", [{"name": "temp buffer"}]),
        ("output", outputs),
    ):
        for item in items:
            size = workspace["size"] if role == "workspace" else next(sizes)
            args.append(
                dict(role=role, name=item["name"], size=size, space=100000 + len(args))
            )

    weights = []
    segments = _segments(r)
    for i, (group, ((size, _), offset)) in enumerate(
        zip(root.tables(4, 65536), segments, strict=True)
    ):
        part = group.tables(1, 1)[0]
        label = part.string(4)
        if label.removeprefix("Buffer") != str(200000 + i):
            raise ValueError(f"Unexpected weight space label at {i}")
        weights.append(
            dict(label=label, space=200000 + i, size=size, file_offset=offset)
        )
    result = dict(
        name=meta["name"],
        core_num=meta["core_num"],
        tile_num=meta["tile_num"],
        kernel=elf,
        args_num=len(args),
        inputs=len(inputs),
        outputs=len(outputs),
        workspace=workspace,
        weight_count=len(weights),
        external_count=sum(w["file_offset"] is None for w in weights),
        weight_bytes=graph["mem_usage"]["weights"],
        stored_weight_bytes=graph["stored_weight_bytes"],
    )
    if not summary:
        result.update(inferred_arguments=args, weights=weights)
    return result


def inspect_execution(path, entry=None, summary=False):
    with ExitStack() as stack:
        data = _open(stack, path)
        if (data[:4] == b"GGUF") != bool(entry):
            raise ValueError("Specify --entry only and always for GGUF files")
        reader = _member(data, entry)
        if reader.magic == b"HMM0":
            return describe(reader, summary)
        return dict(
            models={
                name: describe(child, summary)
                for name, child in _children(reader).items()
            }
        )


def compare_mlir(result, signature):
    """Compare a single-line hmcc function signature, not arbitrary MLIR."""
    if "inferred_arguments" not in result or not signature.startswith(
        "func.func @" + result["name"] + "("
    ):
        raise ValueError("Expected a matching single-graph MLIR signature")
    rows = re.findall(
        r'tensor<([^<>]+), #hmcc<ti [^<>]*?space=(\d+)[^<>]*>>\s*\{hmcc.name = "([^"]+)"\}',
        signature,
    )
    if len(rows) != result["args_num"] or len(rows) != signature.count("hmcc.name"):
        raise ValueError("Unexpected MLIR argument count")
    for (shape, space, name), arg in zip(
        rows, result["inferred_arguments"], strict=True
    ):
        if (name, int(space)) != (arg["name"], arg["space"]):
            raise ValueError(f"MLIR argument mismatch for {name}")
        if arg["role"] == "workspace" and shape != f"{arg['size']}xi8":
            raise ValueError("MLIR workspace size differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--entry")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--compare-mlir", type=Path)
    args = parser.parse_args()
    try:
        result = inspect_execution(
            args.model, args.entry, args.summary and not args.compare_mlir
        )
        if args.compare_mlir:
            with args.compare_mlir.open(encoding="utf-8") as f:
                compare_mlir(result, f.readline(1 << 20))
            result["mlir_match"] = True
            if args.summary:
                del result["inferred_arguments"], result["weights"]
    except (ValueError, OSError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
