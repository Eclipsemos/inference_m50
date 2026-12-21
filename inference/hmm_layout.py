"""Byte coverage of the observed HMM0 and HMMS FlatBuffers layouts."""

from collections import Counter

if __package__:
    from .hmm_weights import _chunks
else:
    from hmm_weights import _chunks


# Slot order. A dot denotes an unobserved slot, never an assumed default.
# Asterisk = vector of table pointers. Ampersand = single table pointer.
_SCHEMA = {
    "HMM0": "&marker str str *group *group workspace *tensor *tensor empty &options *attr weights",
    "marker": "Q Q",
    "options": "I I I I B B B I B",
    "attr": "str B str",
    "group": "elf *part I str *extension",
    "extension": "str B &blob",
    "blob": "blob_data I",
    "part": "Q Q Q I str",
    "tensor": "I I str dim Q dim dim . i . Q",
    "HMMS": "models *part *device *port *port *op",
    "device": "str I",
    "port": "&tensor i . *slice",
    "slice": "&tensor indices I",
    "op": "I *port *port . B union",
    "merge": "indices",
    "launch": "str I ids Q",
    "select": "I",
    "begin": "I B &select",
}
_UNION = {1: "merge", 2: "launch", 5: "select", 6: "begin"}
_WIDTHS = {
    "dim": 8,
    "workspace": 24,
    "indices": 4,
    "ids": 2,
    "empty": 1,
    "blob_data": 1,
}


def layout(reader, full=False):
    root = reader.magic.decode("ascii")
    seen = set()
    regions = {}
    unknown = set()
    shared_tails = 0

    def add(pos, n, label):
        reader.check(pos, n)
        if not n:
            return
        key = (pos, n)
        if regions.setdefault(key, label) != label:
            raise ValueError(f"Conflicting HMM objects at {pos}")

    def walk(t, kind):
        nonlocal shared_tails
        if (t.pos, kind) in seen:
            return
        seen.add((t.pos, kind))
        add(t.vt, t.length, "vtable")
        schema = _SCHEMA[kind].split()
        fields = []
        for slot in range(t.length // 2 - 2):
            p = t._location(slot, "B", True)
            if p is None:
                continue
            spec = schema[slot] if slot < len(schema) else "."
            if spec == ".":
                unknown.add(f"{kind}.{slot}")
                continue
            fmt = (
                spec
                if len(spec) == 1
                else "Q"
                if spec in ("models", "weights")
                else "I"
            )
            t._location(slot, fmt, False)
            fields.append((p, p + dict(I=4, i=4, Q=8, B=1)[fmt]))
            if len(spec) == 1:
                continue
            q = t.ref(slot, fmt)
            if spec == "union":
                tag = t.scalar(4, "B")
                if tag not in _UNION:
                    raise ValueError(f"Unknown operation attributes {tag}")
                spec = "&" + _UNION[tag]
            if spec.startswith("&"):
                walk(reader.table(q), spec[1:])
            elif spec.startswith("*"):
                add(q, 4 + 4 * reader.number(q), spec)
                for child in t.tables(slot, 65536):
                    walk(child, spec[1:])
            elif spec == "str":
                reader.text(q)
                add(q, 5 + reader.number(q), "str")
            elif spec in ("models", "weights", "elf"):
                width = 4 if spec == "elf" else 8
                add(q, width, spec + "_length")
                add(q + width, reader.number(q, fmt), spec)
            else:
                n = reader.number(q)
                if spec == "empty" and n:
                    raise ValueError("Nonempty quantization table")
                add(q, 4 + n * _WIDTHS[spec], spec)
        fields.sort()
        if any(x[1] > y[0] for x, y in zip(fields, fields[1:])):
            raise ValueError(f"Overlapping fields in {kind}")
        end = t.pos + t.size
        # Some stripped decoders reuse a 40-byte vtable layout with the
        # label length in its last four bytes. Never overlap a live field.
        if kind == "part" and t.size == 40 and t._location(4, "I", True):
            if t.ref(4) == end - 4 and fields[-1][1] == end - 4:
                end -= 4
                shared_tails += 1
        add(t.pos, end - t.pos, kind)

    add(0, 8, "header")
    walk(reader.root(), root)
    totals = Counter()
    cursor = 0
    ranges = []

    def record(pos, n, label):
        totals[label] += n
        if full or label in ("unassigned", "unreferenced_table"):
            ranges.append(dict(offset=pos, bytes=n, kind=label))

    def gap(pos, n):
        # A 35B prefill package contains a valid but unreachable table.
        # Report its wire form without assigning it any scheduling semantics.
        if root == "HMMS" and 10 <= n <= 4096:
            for pad in range(min(n - 9, 8)):
                start = pos + pad
                if pad and reader.number(start - 1, "B"):
                    break
                vt = reader.number(start, "H")
                size = reader.number(start + 2, "H")
                if (
                    vt < 6
                    or vt % 2
                    or size < 4
                    or vt + size != n - pad
                    or reader.number(start + vt, "i") != vt
                ):
                    continue
                slots = [reader.number(p, "H") for p in range(start + 4, start + vt, 2)]
                if not any(slots) or any(s and not 4 <= s < size for s in slots):
                    continue
                if pad:
                    record(pos, pad, "zero_gap")
                record(start, vt + size, "unreferenced_table")
                return
        chunks = _chunks(reader.data, reader.start + pos, n)
        record(
            pos,
            n,
            "unassigned" if any(c.count(0) != len(c) for c in chunks) else "zero_gap",
        )

    for (pos, n), kind in sorted(regions.items()) + [((reader.size, 0), "end")]:
        if pos < cursor:
            raise ValueError(f"Overlapping {kind} at {pos}")
        if pos > cursor:
            gap(cursor, pos - cursor)
        if n:
            record(pos, n, kind)
        cursor = pos + n
    return dict(
        file_offset=reader.start,
        bytes=reader.size,
        regions=len(regions),
        shared_descriptor_tails=shared_tails,
        bytes_by_kind=dict(totals),
        unknown_slots=sorted(unknown),
        ranges=ranges,
    )
