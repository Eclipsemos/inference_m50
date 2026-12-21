"""Map, strip or restore XH2 decoder weights. Outputs are standalone HMM0/HMMS."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import mmap
from pathlib import Path
import struct

if __package__:
    from .hmm import _Reader, _SHARED, _directory, _graph, _multi, _weights
else:
    from hmm import _Reader, _SHARED, _directory, _graph, _multi, _weights


def _open(stack, path):
    source = stack.enter_context(Path(path).open("rb"))
    return stack.enter_context(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ))


def _member(data, name):
    if data[:4] == b"GGUF":
        files = _directory(data, inspection=True)[1]
        if name not in files:
            raise ValueError(f"Missing {name}")
        return _Reader(data, *files[name])
    return _Reader(data, 0, len(data))


def _children(reader):
    if reader.magic == b"HMM0":
        _graph(reader)
        return {"": reader}
    if reader.magic != b"HMMS":
        raise ValueError("Expected HMM0 or HMMS")
    package = _multi(reader)
    return {
        name: _Reader(reader.data, reader.start + child["offset"], child["size"])
        for name, child in package["models"].items()
    }


def _segments(reader):
    payload, stored, parts = _weights(reader.root())
    cursor = 0
    result = []
    for part in parts:
        size = part.scalar(0, "Q")
        offset = part.scalar(1, "Q", 0)
        key = (size, part.scalar(2, "Q"))
        if not size:
            raise ValueError("Empty weight segment")
        position = None
        if offset != _SHARED:
            if offset != cursor:
                raise ValueError("Non-contiguous weight storage")
            position = reader.start + payload + offset
            cursor += size
        result.append((key, position))
    if cursor != stored or payload + stored != reader.size:
        raise ValueError("Unaccounted weight bytes or trailing data")
    return result


def _chunks(data, start, size):
    while size:
        length = min(4 << 20, size)
        yield data[start : start + length]
        start += length
        size -= length


def _equal(a, b, size):
    return all(x == y for x, y in zip(_chunks(*a, size), _chunks(*b, size)))


def _resolve(pre, dec, original, digest):
    pre_name, dec_name = pre.root().string(1), dec.root().string(1)
    if "_prefill" in dec_name or "_decode" in pre_name:
        raise ValueError("Prefill and decoder roles do not match")
    if "_decode" in dec_name and dec_name.replace("_decode", "_prefill") != pre_name:
        raise ValueError("Mismatched prefill and decoder graph names")
    if original and original.root().string(1) != dec_name:
        raise ValueError("Original graph name differs")
    sources = {}
    for index, (key, pos) in enumerate(_segments(pre)):
        if pos is None:
            raise ValueError("Prefill references external weights")
        if key in sources:
            raise ValueError("Ambiguous prefill weight key")
        sources[key] = (index, pos)
    segments = _segments(dec)
    full = _segments(original) if original else None
    if full is not None and len(full) != len(segments):
        raise ValueError("Original weight count differs")
    rows, spans = [], []
    for index, (key, pos) in enumerate(segments):
        size, tag = key
        src, offset = sources.get(key, (None, None))
        external = pos is None
        if external and src is None:
            raise ValueError(f"Missing prefill weight for decoder segment {index}")
        if not external and src is not None:
            if not _equal((pre.data, offset), (dec.data, pos), size):
                raise ValueError(f"Weight key matches but content differs at {index}")
        data, start = (pre.data, offset) if external else (dec.data, pos)
        if full is not None:
            expected, old = full[index]
            if (
                expected != key
                or old is None
                or not _equal((data, start), (original.data, old), size)
            ):
                raise ValueError(f"Original content or descriptor differs at {index}")
        row = dict(
            index=index,
            size=size,
            hash=hex(tag),
            shared=src is not None,
            external=external,
            prefill_index=src,
            source_offset=start,
        )
        if digest:
            sha = hashlib.sha256()
            for chunk in _chunks(data, start, size):
                sha.update(chunk)
            row["sha256"] = sha.hexdigest()
        rows.append(row)
        spans.append((data, start, size))
    summary = dict(
        total_headers=len(rows),
        shared_headers=sum(r["shared"] for r in rows),
        external_headers=sum(r["external"] for r in rows),
        logical_bytes=sum(r["size"] for r in rows),
        external_bytes=sum(r["size"] for r in rows if r["external"]),
        shareable_bytes=sum(r["size"] for r in rows if r["shared"]),
    )
    return dict(summary=summary, weights=rows), spans


def _set(header, table, field, value):
    pos = table._location(field, "Q", True)
    if pos is None:
        if value:
            raise ValueError("Cannot update omitted offset")
        return
    if pos + 8 > len(header):
        raise ValueError("Invalid header location")
    struct.pack_into("<Q", header, pos, value)


def _add_offset(header, group, part, offset):
    # Older writers omit zero offsets. Append a replacement table and redirect
    # only this element of the group's vector. Keep the original data alignment.
    if part.length != 14 or part._location(1, "Q", True) is not None:
        raise ValueError("Unsupported weight table")
    name = part.string(4).encode()
    slot = group.ref(1) + 4
    start = len(header)
    if slot + 4 > start or start % 8:
        raise ValueError("Invalid segment vector")
    header.extend(bytes(6))
    header.extend(struct.pack("<7H", 14, 36, 28, 20, 12, 8, 4))
    struct.pack_into("<I", header, slot, len(header) - slot)
    header.extend(
        struct.pack(
            "<iIIQQQ",
            14,
            32,
            part.scalar(3),
            part.scalar(2, "Q"),
            offset,
            part.scalar(0, "Q"),
        )
    )
    header.extend(struct.pack("<I", len(name)) + name + b"\0")
    header.extend(bytes((start - len(header)) % 64))


def _rewrite(dec, report, spans, strip):
    root = dec.root()
    payload, _, parts = _weights(root)
    header = bytearray(dec.data[dec.start : dec.start + payload - 8])
    groups = root.tables(4, 65536)
    kept = []
    cursor = 0
    for group, part, row, span in zip(groups, parts, report["weights"], spans):
        offset = _SHARED if strip and row["shared"] else cursor
        if offset and part._location(1, "Q", True) is None:
            _add_offset(header, group, part, offset)
        else:
            _set(header, part, 1, offset)
        if offset != _SHARED:
            kept.append(span)
            cursor += row["size"]
    _set(header, root, 11, len(header) - root._location(11, "Q"))
    header.extend(struct.pack("<Q", cursor))
    return header, kept, cursor + len(header)


def _write(path, dec, plans):
    if dec.magic == b"HMMS":
        root = dec.root()
        p = root.ref(0, "Q")
        if p + 8 + dec.number(p, "Q") != dec.size:
            raise ValueError("Unsupported HMMS trailer")
        outer = bytearray(dec.data[dec.start : dec.start + p + 8])
        cursor = 0
        previous = 0
        for entry, (_, _, size) in zip(root.tables(1, 64), plans):
            if entry.scalar(1, "Q", 0) != previous:
                raise ValueError("Non-contiguous HMMS models")
            previous += entry.scalar(0, "Q")
            _set(outer, entry, 0, size)
            _set(outer, entry, 1, cursor)
            cursor += size
        if previous != dec.number(p, "Q"):
            raise ValueError("Unaccounted HMMS data")
        struct.pack_into("<Q", outer, p, cursor)
    else:
        outer = b""
    dest = Path(path)
    stream = dest.open("xb")
    try:
        with stream:
            stream.write(outer)
            for header, spans, _ in plans:
                stream.write(header)
                for span in spans:
                    for block in _chunks(*span):
                        stream.write(block)
        with ExitStack() as stack:
            emitted = _member(_open(stack, dest), "decoder.hmm")
            children = _children(emitted)
            inputs = _children(dec)
            if children.keys() != inputs.keys():
                raise ValueError("Rewritten model names differ")
            for (name, child), (_, _, size) in zip(children.items(), plans):
                before = _segments(inputs[name])
                after = _segments(child)
                if child.size != size or [k for k, _ in before] != [
                    k for k, _ in after
                ]:
                    raise ValueError("Rewritten size or weight descriptors differ")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def compare_list(report, reference):
    """Verify the ordered weights of a single-graph hmmstrip --list report."""
    if (
        not isinstance(reference, dict)
        or not isinstance(reference.get("weights"), list)
        or "weights" not in report
    ):
        raise ValueError("Expected single-graph hmmstrip list")
    rows = report["weights"]
    if len(reference["weights"]) != len(rows):
        raise ValueError("Reference weight count differs")
    for i, (row, ref) in enumerate(zip(rows, reference["weights"])):
        if not isinstance(ref, dict) or any(
            row[key] != ref.get(key) for key in ("shared", "size", "hash")
        ):
            raise ValueError(f"Reference weight mismatch at {i}")


def map_weights(
    source,
    decoder=None,
    *,
    original=None,
    digest=False,
    strip=None,
    restore=None,
    reference=None,
    mtp=False,
):
    """Return a JSON manifest. With one input, read both members from a GGUF."""
    if strip and restore:
        raise ValueError("Select either strip or restore")
    with ExitStack() as stack:
        data = _open(stack, source)
        if decoder is None and data[:4] != b"GGUF":
            raise ValueError("Supply a decoder file or a GGUF pair")
        suffix = "_mtp.hmm" if mtp else ".hmm"
        pre = _member(data, "prefill" + suffix)
        dec = _member(_open(stack, decoder) if decoder else data, "decoder" + suffix)
        sources = _children(pre)
        targets = _children(dec)
        originals = (
            _children(_member(_open(stack, original), "decoder" + suffix))
            if original
            else {}
        )
        if original and originals.keys() != targets.keys():
            raise ValueError("Original model names differ")
        matches = {k: k.replace("_decode_", "_prefill_") for k in targets}
        if len(sources) != len(targets) or set(matches.values()) != sources.keys():
            raise ValueError("Prefill/decoder model names differ")
        reports, plans = {}, []
        for name, target in targets.items():
            report, spans = _resolve(
                sources[matches[name]], target, originals.get(name), digest
            )
            reports[name] = report
            if strip or restore:
                plans.append(_rewrite(target, report, spans, bool(strip)))
        result = reports[""] if dec.magic == b"HMM0" else {"models": reports}
        if reference is not None:
            compare_list(result, reference)
        if strip or restore:
            _write(strip or restore, dec, plans)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="GGUF pair or standalone prefill")
    parser.add_argument("decoder", nargs="?", type=Path)
    parser.add_argument(
        "--mtp",
        action="store_true",
        help="Use prefill_mtp.hmm and decoder_mtp.hmm in GGUF files",
    )
    parser.add_argument(
        "--original", type=Path, help="Compare every resolved byte with a full decoder"
    )
    parser.add_argument("--compare-list", type=Path, help="Vendor hmmstrip --list JSON")
    parser.add_argument(
        "--sha256", action="store_true", help="Hash each resolved segment"
    )
    parser.add_argument("--summary", action="store_true", help="Omit the segment list")
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--strip", type=Path, help="Write a deduplicated decoder to a new file"
    )
    output.add_argument(
        "--restore", type=Path, help="Write a full decoder to a new file"
    )
    args = parser.parse_args()
    try:
        reference = (
            json.loads(args.compare_list.read_bytes()) if args.compare_list else None
        )
        report = map_weights(
            args.source,
            args.decoder,
            original=args.original,
            digest=args.sha256,
            strip=args.strip,
            restore=args.restore,
            reference=reference,
            mtp=args.mtp,
        )
        if args.summary:
            for model in report.get("models", {"": report}).values():
                del model["weights"]
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
