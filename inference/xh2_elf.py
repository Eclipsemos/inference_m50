"""Read the ELF payload of an XH2 HMM0 without loading device code."""

import hashlib
import struct

if __package__:
    from .hmm_weights import _chunks
else:
    from hmm_weights import _chunks


def digest(data, offset, size):
    h = hashlib.sha256()
    for chunk in _chunks(data, offset, size):
        h.update(chunk)
    return h.hexdigest()


def _name(table, start):
    end = table.find(b"\0", start)
    if end < 0 or end - start > 4096:
        raise ValueError("Invalid ELF name")
    return table[start:end].decode("utf-8")


def encode_tables(elf):
    """Serialize metadata independently. Executable and string bytes stay intact."""
    programs, sections = elf["programs"], elf["sections"]
    yield (
        0,
        struct.pack(
            "<16sHHIQQQI6H",
            bytes.fromhex(elf["ident"]),
            2,
            elf["machine"],
            1,
            elf["entry"],
            elf["program_offset"],
            elf["section_offset"],
            elf["flags"],
            64,
            56,
            len(programs),
            64,
            len(sections),
            elf["name_table"],
        ),
    )
    for i, p in enumerate(programs):
        yield (
            elf["program_offset"] + 56 * i,
            struct.pack(
                "<II6Q",
                p["type"],
                p["flags"],
                p["offset"],
                p["address"],
                p["physical"],
                p["bytes"],
                p["memory_bytes"],
                p["alignment"],
            ),
        )
    symbols = iter(elf["symbols"])
    for i, s in enumerate(sections):
        yield (
            elf["section_offset"] + 64 * i,
            struct.pack(
                "<II4QIIQQ",
                s["name_offset"],
                s["type"],
                s["flags"],
                s["address"],
                s["offset"],
                s["bytes"],
                s["link"],
                s["info"],
                s["alignment"],
                s["stride"],
            ),
        )
        if s["type"] == 2:
            for j in range(s["bytes"] // 24):
                sym = next(symbols, None)
                if sym is None:
                    raise ValueError("Missing ELF symbol")
                yield (
                    s["offset"] + 24 * j,
                    struct.pack(
                        "<IBBHQQ",
                        sym["name_offset"],
                        (sym["binding"] << 4) | sym["type"],
                        sym["other"],
                        sym["section"],
                        sym["address"],
                        sym["bytes"],
                    ),
                )
    if next(symbols, None) is not None:
        raise ValueError("Surplus ELF symbols")


def verify_tables(data, elf):
    total = 0
    for pos, encoded in encode_tables(elf):
        start = elf["file_offset"] + pos
        if data[start : start + len(encoded)] != encoded:
            raise ValueError(f"ELF metadata round trip differs at {start}")
        total += len(encoded)
    return total


def _symbols(r, sections, strings, full):
    result = []
    for tab in sections:
        if tab["type"] != 2:
            continue
        link = tab["link"]
        count, remainder = divmod(tab["bytes"], 24)
        if (
            link >= len(sections)
            or tab["stride"] != 24
            or remainder
            or not 0 < count <= 262144
            or tab["info"] > count
        ):
            raise ValueError("Invalid ELF symbol table")
        names = strings(link)
        for j in range(count):
            pos = r.start + tab["offset"] + j * 24
            name, info, other, index, addr, size = struct.unpack_from(
                "<IBBHQQ", r.data, pos
            )
            row = dict(
                name=_name(names, name),
                name_offset=name,
                section=index,
                address=addr,
                bytes=size,
                binding=info >> 4,
                type=info & 15,
                other=other,
            )
            if index not in (0, 0xFFF1):
                if index >= len(sections):
                    raise ValueError("Invalid ELF symbol section")
                sec = sections[index]
                delta = addr - sec["address"]
                if delta < 0 or delta + size > sec["bytes"]:
                    raise ValueError("ELF symbol outside section")
                if sec["type"] != 8:
                    row["file_offset"] = r.start + sec["offset"] + delta
            result.append(row)
    functions = [
        s for s in result if s["type"] == 2 and s.get("file_offset") is not None
    ]
    # Mark only explicitly sized functions. Unlabelled bytes can still be code.
    coverage = []
    for i, section in enumerate(sections):
        if section["type"] != 1 or not section["flags"] & 4:
            continue
        begin = r.start + section["offset"]
        end = begin + section["bytes"]
        cursor = begin
        gaps = []
        for sym in sorted(functions, key=lambda x: x["file_offset"]):
            if sym["section"] != i or not sym["bytes"]:
                continue
            start = sym["file_offset"]
            if start > cursor:
                gaps.append(dict(file_offset=cursor, bytes=start - cursor))
            cursor = max(cursor, start + sym["bytes"])
        if cursor < end:
            gaps.append(dict(file_offset=cursor, bytes=end - cursor))
        coverage.append(
            dict(
                section=i,
                function_bytes=section["bytes"] - sum(x["bytes"] for x in gaps),
                unattributed=gaps,
            )
        )
    summary = dict(
        symbol_count=len(result),
        function_count=len(functions),
        function_coverage=coverage,
        named_entries=[s for s in functions if s["name"] in ("_start", "kernel_entry")],
    )
    if full:
        summary["symbols"] = result
    return summary


def inspect_elf(r, kernel, *, full=False, hashes=False):
    """Decode tables after hmm_execution has resolved the unique entry LOAD."""

    def unpack(fmt, pos):
        r.check(pos, struct.calcsize("<" + fmt))
        return struct.unpack_from("<" + fmt, r.data, r.start + pos)

    ph, sh, flags, eh, ps, np, ss, ns, si = unpack("QQI6H", 32)
    if (eh, ps, ss) != (64, 56, 64) or not (0 < np <= 64 and 0 < si < ns <= 256):
        raise ValueError("Unsupported ELF table layout")
    regions = [
        (0, eh, "header"),
        (ph, ps * np, "program_headers"),
        (sh, ss * ns, "section_headers"),
    ]
    programs = []
    for i in range(np):
        t, f, p, v, a, n, m, align = unpack("II6Q", ph + i * ps)
        r.check(p, n)
        if t == 1 and (
            n > m or (align > 1 and (align & (align - 1) or (p - v) % align))
        ):
            raise ValueError("Invalid ELF LOAD size or alignment")
        if t == 1 and i != kernel["load_index"]:
            raise ValueError("Unsupported extra ELF LOAD")
        programs.append(
            dict(
                type=t,
                flags=f,
                offset=p,
                address=v,
                physical=a,
                bytes=n,
                memory_bytes=m,
                alignment=align,
            )
        )
    sections = []
    for i in range(ns):
        name, t, f, v, p, n, link, info, align, stride = unpack("II4QIIQQ", sh + i * ss)
        if t != 8:
            r.check(p, n)
        if align > 1 and (align & (align - 1) or v % align):
            raise ValueError("Invalid ELF section alignment")
        sections.append(
            dict(
                name=name,
                name_offset=name,
                type=t,
                flags=f,
                address=v,
                offset=p,
                bytes=n,
                link=link,
                info=info,
                alignment=align,
                stride=stride,
            )
        )

    def strings(index):
        sec = sections[index]
        start = r.start + sec["offset"]
        if sec["type"] != 3 or not 0 < sec["bytes"] <= 16 << 20:
            raise ValueError("Invalid ELF string table")
        return r.data[start : start + sec["bytes"]]

    names = strings(si)
    for i, s in enumerate(sections):
        s["name"] = _name(names, s["name"])
        if s["type"] != 8 and s["bytes"]:
            regions.append((s["offset"], s["bytes"], f"section[{i}]"))
    for i, p in enumerate(programs):
        if p["type"] != 1 and p["bytes"]:
            regions.append((p["offset"], p["bytes"], f"segment[{i}]"))
    # The LOAD is a second view of the entry section, not a separate file range.
    load = programs[kernel["load_index"]]
    if (load["offset"], load["bytes"], load["memory_bytes"]) != (
        kernel["section_offset"],
        kernel["section_bytes"],
        kernel["section_bytes"],
    ):
        raise ValueError("LOAD differs from the driver upload extent")
    image = r.start + load["offset"]
    entry = image + kernel["entry"] - load["address"]
    if not image <= entry < image + load["bytes"]:
        raise ValueError("Invalid entry mapping")
    cursor = 0
    ranges = []
    for pos, n, kind in sorted(regions) + [(r.size, 0, "end")]:
        r.check(pos, n)
        if pos < cursor:
            raise ValueError("Overlapping ELF file regions")
        if pos > cursor:
            zeros = not any(
                c.count(0) != len(c)
                for c in _chunks(r.data, r.start + cursor, pos - cursor)
            )
            ranges.append(
                dict(
                    offset=cursor,
                    bytes=pos - cursor,
                    kind="zero_gap" if zeros else "unassigned",
                )
            )
        if n:
            ranges.append(dict(offset=pos, bytes=n, kind=kind))
        cursor = pos + n
    result = dict(
        file_offset=r.start,
        ident=r.data[r.start : r.start + 16].hex(),
        program_offset=ph,
        section_offset=sh,
        name_table=si,
        bytes=r.size,
        flags=flags,
        entry=kernel["entry"],
        machine=kernel["machine"],
        entry_file_offset=entry,
        upload_file_offset=image,
        upload_bytes=load["bytes"],
        load_index=kernel["load_index"],
        programs=programs,
        sections=sections,
        ranges=ranges,
        **_symbols(r, sections, strings, full),
    )
    if full:
        result["reencoded_bytes"] = verify_tables(r.data, result)
    if hashes:
        result.update(
            elf_sha256=digest(r.data, r.start, r.size),
            upload_sha256=digest(r.data, image, load["bytes"]),
        )
    return result
