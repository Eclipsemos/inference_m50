"""Inspect control flow and custom instruction groups in standalone XH2 kernels."""

import argparse
import hashlib
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

from .hmm_executable import inspect_file
from .xh2_isa import PACKETS, SHORT, decode, destination, propagate


PRIMITIVE = re.compile(r"primitive_(\w+?)_(\d+)_tile(\d+)_hartid(\d+)")
COMPLETE = set(PACKETS.values()) | SHORT
PREFIXES = {seq[:i] for seq in COMPLETE for i in range(1, len(seq))}


def code_extent(elf, image):
    """Accept contiguous function coverage or a conservative stripped prefix."""
    base = elf["programs"][elf["load_index"]]["address"]
    if base % 4 or base != elf["entry"] or len(image) != elf["upload_bytes"]:
        raise ValueError("Expected entry at aligned upload start")
    funcs = {}
    end = base
    for s in sorted(elf["symbols"], key=lambda s: s["address"]):
        if s["type"] != 2:
            continue
        n = s["bytes"]
        if s["address"] != end or not n or n % 4 or end + n > base + len(image):
            raise ValueError("Expected contiguous aligned function symbols")
        funcs[end] = s["name"]
        end += n
    if funcs:
        return base, end, funcs
    # Each measured stripped kernel ends with a return/jump before a string
    # table or signed offsets. Never restart decoding past the first gap.
    for off in range(0, len(image) - 3, 4):
        if image[off] & 3 != 3:
            break
        end += 4
    n = end - base
    tail = image[n:]
    if not n or len(tail) < 4 or not re.search(rb"primitive_\w+\x00", tail):
        raise ValueError("Missing stripped code/data boundary")
    last = decode(struct.unpack_from("<I", image, n - 4)[0])
    if last.op not in ("jal", "jalr") or last.rd != 0:
        raise ValueError("Unexpected fallthrough to stripped data")
    return base, end, funcs


def control_flow(base, end, funcs, image, full):
    targets = set(funcs)
    calls = Counter()
    edges = Counter()
    kinds = Counter()
    prev = None
    source = base
    for i, (x,) in enumerate(struct.iter_unpack("<I", memoryview(image)[: end - base])):
        pc = base + i * 4
        if pc in funcs:
            source = pc
            prev = None
        if x & 127 in (0x63, 0x67, 0x6F):
            ins = decode(x)
            addr = destination(pc, ins, prev)
            if addr is not None:
                if addr % 4 or not base <= addr < end:
                    raise ValueError(f"Invalid target {addr:#x} at {pc:#x}")
                targets.add(addr)
                if ins.rd == 1:
                    if funcs and addr not in funcs:
                        raise ValueError(f"Call outside function entries at {pc:#x}")
                    calls[addr] += 1
                    kinds["call"] += 1
                    if full and funcs:
                        edges[source, addr] += 1
                else:
                    kinds["branch" if ins.rd is None else "jump"] += 1
            elif ins.rd == 0 and ins.rs1 == 1 and ins.imm == 0:
                kinds["return"] += 1
            else:
                kinds["indirect"] += 1
        prev = decode(x) if x & 127 == 0x17 else None
    flow = dict(counts=kinds, call_targets=len(calls))
    if full:
        flow["calls"] = dict(sorted(calls.items()))
        flow["edges"] = [
            dict(source=a, target=b, sites=n) for (a, b), n in edges.items()
        ]
    return flow, targets


def analyze(elf, image, *, full=False, pc=None, count=16, observe=None):
    base, end, funcs = code_extent(elf, image)
    if pc is not None and (pc % 4 or not base <= pc < end or not 1 <= count <= 4096):
        raise ValueError("Invalid instruction window")
    flow, targets = control_flow(base, end, funcs, image, full)
    instructions, groups, system = Counter(), Counter(), Counter()
    function_rows = []
    by_family = defaultdict(Counter)
    window = []
    seq = ()
    fields = []
    family = None
    name = None
    previous = None
    spaced = 0
    variants = Counter()
    regs = defaultdict(lambda: None, {0: 0})
    for i, (x,) in enumerate(struct.iter_unpack("<I", memoryview(image)[: end - base])):
        addr = base + i * 4
        if addr in targets:
            if seq:
                raise ValueError(f"Target inside instruction group at {addr:#x}")
            regs.clear()
            regs[0] = 0
        if addr in funcs:
            previous = None
            name = funcs[addr]
            match = PRIMITIVE.search(name)
            family = match[1] if match else None
            row = dict(address=addr, name=name, groups=Counter())
            if match:
                row.update(
                    family=family,
                    index=int(match[2]),
                    tile=int(match[3]),
                    hart=int(match[4]),
                )
                by_family[family]["functions"] += 1
            function_rows.append(row)
        try:
            ins = decode(x)
        except ValueError as exc:
            raise ValueError(f"{exc} at {addr:#x}") from exc
        op = ins.op
        instructions[op] += 1
        if pc is not None and pc <= addr < pc + count * 4:
            detail = dict(pc=addr, word=f"{x:08x}", function=name, **ins._asdict())
            if op == "custom":
                detail.update(
                    funct7=detail.pop("imm"),
                    funct3=x >> 12 & 7,
                    rs1_value=regs[ins.rs1],
                    rs2_value=regs[ins.rs2],
                )
            target = destination(addr, ins, previous)
            if target is not None:
                detail.update(target=target, target_name=funcs.get(target))
            window.append(detail)
        if op == "custom":
            if not seq:
                start = addr
                fields = []
            seq += (ins.imm,)
            if observe:
                fields.extend(regs[r] for r in (ins.rs1, ins.rs2) if r is not None)
            if seq in COMPLETE:
                key = ins.imm
                groups[key] += 1
                spaced += addr - start != 4 * (len(seq) - 1)
                if seq in SHORT:
                    variants[",".join(map(str, seq))] += 1
                seq = ()
                if name is not None:
                    row["groups"][key] += 1
                if family:
                    by_family[family][str(key)] += 1
                if observe:
                    observe(start, key, tuple(fields))
            elif seq not in PREFIXES:
                raise ValueError(f"Broken instruction group at {addr:#x}")
        if op == "system_ext":
            system[hex(ins.imm)] += 1
        if op.startswith("b") or op in ("jal", "jalr", "ecall", "system_ext"):
            if seq:
                raise ValueError(f"Control transfer inside group at {addr:#x}")
            regs.clear()
            regs[0] = 0
        elif op.endswith("_raw"):
            regs.clear()
            regs[0] = 0
        elif pc is not None or observe:
            propagate(regs, addr, ins)
        previous = ins
    if seq:
        raise ValueError("Incomplete final instruction group")
    tail = image[end - base :]
    result = dict(
        upload_sha256=hashlib.sha256(image).hexdigest(),
        base=base,
        end=end,
        boundary="symbols" if funcs else "candidate",
        functions=len(funcs),
        tail_bytes=len(tail),
        markers=sorted(
            {m.decode() for m in re.findall(rb"primitive_\w+(?=\x00)", tail)}
        ),
        words=sum(instructions.values()),
        instructions=instructions,
        system_ext=system,
        flow=flow,
        groups=groups,
        short_groups=variants,
        interleaved_groups=spaced,
        primitives=dict(by_family),
    )
    if full:
        result["symbols"] = function_rows
    if pc is not None:
        result["window"] = window
    return result


def inspect_operator(path, **kwargs):
    path = Path(path)
    with path.open("rb") as f:
        if f.read(8)[4:] != b"HMM0":
            raise ValueError("Expected a standalone HMM0")
        graph = inspect_file(path, full=True)[path.name]
        elf = graph["elf"]
        f.seek(elf["upload_file_offset"])
        image = f.read(elf["upload_bytes"])
    result = analyze(elf, image, **kwargs)
    return dict(name=graph["execution"]["name"], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--full", action="store_true", help="Include functions and direct calls"
    )
    parser.add_argument(
        "--pc", type=lambda n: int(n, 0), help="First virtual address to decode"
    )
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    try:
        row = inspect_operator(args.model, full=args.full, pc=args.pc, count=args.count)
    except (ValueError, OSError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
