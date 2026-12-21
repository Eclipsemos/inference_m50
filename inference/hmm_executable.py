"""Map HMM0 executables and HMMS schedules without a vendor runtime."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import struct

if __package__:
    from .hmm import _Reader, _directory
    from .hmm_execution import describe
    from .hmm_layout import layout
    from .hmms_schedule import schedule
    from .hmm_weights import _children, _chunks, _member, _open
    from .xh2_elf import inspect_elf
else:
    from hmm import _Reader, _directory
    from hmm_execution import describe
    from hmm_layout import layout
    from hmms_schedule import schedule
    from hmm_weights import _children, _chunks, _member, _open
    from xh2_elf import inspect_elf


def _extensions(kernel, elf):
    if not kernel._location(4, "I", True):
        return []
    rows = []
    for ext in kernel.tables(4, 128):
        blob = ext.r.table(ext.ref(2))
        p = blob.ref(0)
        if (
            ext.string(0) != "header"
            or ext.scalar(1, "B") != 2
            or ext.r.number(p) != 32
        ):
            raise ValueError("Unknown kernel extension")
        ext.r.check(p + 4, 32)
        magic, version, size, field1, field2 = struct.unpack_from(
            "<4sIQQQ", ext.r.data, ext.r.start + p + 4
        )
        if (
            magic != b"LPDH"
            or size + 1 != elf["bytes"]
            or ext.r.data[elf["file_offset"] + size] != 0
        ):
            raise ValueError("LPDH and ELF length mismatch")
        rows.append(
            dict(
                magic="LPDH",
                file_offset=ext.r.start + p + 4,
                version=version,
                elf_bytes=size,
                raw16=field1,
                raw24=field2,
                blob_type=blob.scalar(1),
            )
        )
    return rows


def _graph(r, full, hashes):
    d = describe(r, not full)
    root = r.root()
    kernel = root.tables(3, 1)[0]
    k = d["kernel"]
    elf = inspect_elf(
        _Reader(r.data, k["file_offset"], k["bytes"]), k, full=full, hashes=hashes
    )
    attrs = _extensions(kernel, elf)
    marker = {}
    if root._location(0, "I", True):
        t = r.table(root.ref(0))
        marker = {
            str(i): hex(t.scalar(i, "Q")) for i in (0, 1) if t._location(i, "Q", True)
        }
    opts = r.table(root.ref(9))
    options = {
        str(i): opts.scalar(i, fmt)
        for i, fmt in enumerate("IIIIBBBIB")
        if opts._location(i, fmt, True)
    }
    p = root.ref(5) + 4
    data = dict(
        layout=layout(r, full),
        marker=marker,
        options=options,
        raw2=root.string(2) if root._location(2, "I", True) else None,
        extensions=attrs,
        elf=elf,
        execution=d,
        workspace_words=[
            r.number(p, "Q"),
            r.number(p + 8, "Q"),
            r.number(p + 16),
            r.number(p + 20),
        ],
    )
    weight_names = Counter()
    prefix = ""
    for i, w in enumerate(root.tables(4, 65536)):
        part = w.tables(1, 1)[0]
        label = part.string(4)
        prefix += label
        name = w.string(3) if w._location(3, "I", True) else None
        weight_names[
            "cumulative"
            if name == prefix
            else "single"
            if name == label
            else "absent"
            if name is None
            else "other"
        ] += 1
        if full:
            d["weights"][i].update(
                tag=hex(part.scalar(2, "Q")),
                raw3=part.scalar(3, default=0),
                descriptor_offset=r.start + part.pos,
            )
    data["weight_names"] = dict(weight_names)
    if full:
        data["attributes"] = {t.string(0): t.string(2) for t in root.tables(10, 128)}
        for arg, t in zip(
            [arg for arg in d["inferred_arguments"] if arg["role"] != "workspace"],
            root.tables(6, 4096) + root.tables(7, 4096),
            strict=True,
        ):
            arg.update(
                shape=t.dimensions(3),
                stride=t.dimensions(5),
                block=t.dimensions(6),
                dtype_code=t.scalar(1),
                descriptor_offset=r.start + t.pos,
            )
    return data


def _inspect(r, full, hashes):
    if r.magic == b"HMM0":
        return dict(format="HMM0", **_graph(r, full, hashes))
    children = _children(r)
    start = r.root().ref(0, "Q") + 8
    cursor = start
    for child in sorted(children.values(), key=lambda c: c.start):
        if child.start != r.start + cursor:
            raise ValueError("Non-contiguous HMMS children")
        cursor += child.size
    if cursor != r.size or cursor != start + r.number(start - 8, "Q"):
        raise ValueError("Unaccounted HMMS payload")
    return dict(
        format="HMMS",
        layout=layout(r, full),
        schedule=schedule(r, children, full),
        models={name: _graph(child, full, hashes) for name, child in children.items()},
    )


def graphs(result):
    for member, item in result.items():
        for child, graph in item.get("models", {"": item}).items():
            yield member, child, graph


def inspect_file(path, entry=None, *, full=False, hashes=False, export=None):
    with ExitStack() as stack:
        data = _open(stack, path)
        if data[:4] == b"GGUF":
            names = [
                n
                for n in _directory(data, inspection=True)[1]
                if n.endswith((".hmm", ".hmms"))
            ]
            if not names or (entry is not None and entry not in names):
                raise ValueError("Missing HMM entry")
            names = [entry] if entry is not None else names
        elif entry is not None:
            raise ValueError("--entry requires a GGUF")
        else:
            names = [None]
        result = {
            name or Path(path).name: _inspect(_member(data, name), full, hashes)
            for name in names
        }
        if export is not None:
            dest = Path(export)
            dest.mkdir()
            for i, (_, _, graph) in enumerate(graphs(result)):
                elf = graph["elf"]
                filename = f"kernel-{i:03}.elf"
                with (dest / filename).open("xb") as out:
                    for chunk in _chunks(data, elf["file_offset"], elf["bytes"]):
                        out.write(chunk)
                elf["export"] = filename
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--entry")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include table ranges, symbols, tensors and per-operation bindings",
    )
    parser.add_argument(
        "--hashes",
        action="store_true",
        help="Hash the ELF and device upload separately",
    )
    parser.add_argument(
        "--export", type=Path, help="Export ELF vectors into a new directory"
    )
    args = parser.parse_args()
    try:
        result = inspect_file(
            args.path,
            args.entry,
            full=args.full,
            hashes=args.hashes,
            export=args.export,
        )
    except (ValueError, OSError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
