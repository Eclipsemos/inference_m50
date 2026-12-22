"""Trace the scalar dispatch of the measured two-core XH2 MatMul, offline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
from functools import lru_cache

from inference.xh2_isa import MASK, decode, signed
from inference.xh2_packet import parameters, schedule
from inference.xh2_te_codegen import generate
from inference.hmm_executable import inspect_file

BASE = 0x40000
PARAM = 0x2000000
IO = 0x1008010000
SCHED = 0x1008020000
DEFAULT = (0x1100000000, 0x1200000000, 0x1300000000, 0x1400000000)
RELOCATED = (0x1131234040, 0x1323238040, 0x1237890080, 0x1418000540)
REFERENCE = "bf0aa0a28c55f69a99a0f3f5029045a8db78e59cb766a68919ad0042f54bae9c"
REFERENCES = {
    2048: REFERENCE,
    4096: "7f21c1e7af461df014353ee88e0b6da3aa2dd3904aa404c76d08b9abe6dd29d6",
}

_LOAD = {"ld": 8, "lw": 4, "lwu": 4, "lhu": 2, "lh": 2, "lb": 1, "lbu": 1}
_STORE = {"sd": 8, "sw": 4, "sh": 2, "sb": 1}
decode_word = lru_cache(maxsize=32768)(decode)


def trace(image, hart, buffers=DEFAULT, chip=1):
    """Model scalar instructions only. Yield PC, funct7 or SYSTEM, and operands.

    Status writes are ignored. The version read is supplied as a fixture.
    No tensor data or timing is simulated.
    """
    if not 0 <= hart < 32 or len(buffers) != 4 or any(x % 64 for x in buffers):
        raise ValueError("Expected a valid hart and four aligned buffers")
    a, b, y, workspace = buffers
    packet = parameters(SCHED, workspace, IO, 3)
    segments = [
        (PARAM, packet),
        (IO, struct.pack("<3Q", a, b, y)),
        (SCHED, schedule()),
        (BASE, image),
    ]
    yield from walk(image, hart, segments, chip)


def walk(image, hart, segments, chip=1, *, access=None):
    """Trace a scalar entry. In address-only mode, access(addr, size, write)
    checks tensor reads and writes. Only integer control flow is simulated.
    Floating-point values are placeholders and must not control addresses.
    """
    stack = {}
    regs = [0] * 32
    pc = BASE

    def read(addr, n):
        if 0x1000000 <= addr < 0x1008000:
            return int.from_bytes(
                bytes(stack[i] for i in range(addr, addr + n)), "little"
            )
        for start, data in segments:
            off = addr - start
            if 0 <= off <= len(data) - n:
                return int.from_bytes(data[off : off + n], "little")
        if access is not None:
            return access(addr, n, False)
        raise ValueError(f"Unmapped read {addr:#x} at {pc:#x}")

    for _ in range(500000):
        if not BASE <= pc <= BASE + len(image) - 4 or pc % 4:
            raise ValueError(f"Invalid PC {pc:#x}")
        ins = decode_word(struct.unpack_from("<I", image, pc - BASE)[0])
        op, d, r, t, v = ins
        x, z = regs[r or 0], regs[t or 0]
        nxt = pc + 4
        if op == "custom":
            yield pc, v, x, z
        elif op == "system_ext":
            yield pc, v, 0, 0
            if v == 0xFC0:
                return
        elif op == "csrrs":
            out = {0xCF3: PARAM << 24, 0xCF2: hart, 0x7F2: chip << 32}[v]
        elif op in ("csrrw", "fence.i"):
            if d or (op == "csrrw" and v not in (0x7F1, 0x7F2)):
                raise ValueError("Unsupported CSR write")
        elif op in _LOAD:
            width = _LOAD[op]
            out = read((x + v) & MASK, width)
            if not op.endswith("u"):
                out = signed(out, width * 8)
        elif op in _STORE:
            addr = (x + v) & MASK
            if 0x1000000 <= addr <= 0x1008000 - _STORE[op]:
                for i in range(_STORE[op]):
                    stack[addr + i] = z >> (8 * i) & 255
            elif access is not None:
                access(addr, _STORE[op], True)
            else:
                raise ValueError(f"Unexpected store to {addr:#x}")
        elif access is not None and op == "fp_memory_raw":
            store = (v & 127) == 0x27
            offset = ((v >> 25) << 5 | (v >> 7 & 31)) if store else v >> 20
            access((regs[v >> 15 & 31] + signed(offset, 12)) & MASK, 4, store)
        elif access is not None and op == "fp_raw":
            # Only fmv.x.w and fmv.x.h in the history code write an integer
            # register. Data moves are never used for control flow here.
            if v & 127 == 0x53 and v >> 25 in (112, 114):
                d = (v >> 7) & 31
                out = 0
        elif op == "jal":
            out = nxt
            nxt = pc + v
        elif op == "jalr":
            out = nxt
            nxt = (x + v) & ~1
        elif op.startswith("b"):
            if {
                "beq": x == z,
                "bne": x != z,
                "blt": signed(x, 64) < signed(z, 64),
                "bge": signed(x, 64) >= signed(z, 64),
                "bltu": x < z,
                "bgeu": x >= z,
            }[op]:
                nxt = pc + v
        elif op == "lui":
            out = v
        elif op == "auipc":
            out = pc + v
        elif op in ("addi", "addiw"):
            out = x + v
        elif op == "slli":
            out = x << v
        elif op == "srli":
            out = x >> v
        elif op == "srai":
            out = signed(x, 64) >> v
        elif op == "srliw":
            out = (x & 0xFFFFFFFF) >> v
        elif op == "sllw":
            out = x << (z & 31)
        elif op == "srlw":
            out = (x & 0xFFFFFFFF) >> (z & 31)
        elif op == "sll":
            out = x << (z & 63)
        elif op == "or":
            out = x | z
        elif op == "and":
            out = x & z
        elif op == "xor":
            out = x ^ z
        elif op == "andi":
            out = x & v
        elif op == "xori":
            out = x ^ v
        elif op == "sltiu":
            out = int(x < (v & MASK))
        elif op == "sltu":
            out = int(x < z)
        elif op == "slt":
            out = int(signed(x, 64) < signed(z, 64))
        elif op in ("add", "addw"):
            out = x + z
        elif op == "sub":
            out = x - z
        elif op == "mul":
            out = x * z
        else:
            raise ValueError(f"Unknown operation {op} at {pc:#x}")
        if d:
            if op in ("addiw", "addw", "sllw", "srlw", "srliw"):
                out = signed(out & 0xFFFFFFFF, 32)
            regs[d] = out & MASK
        pc = nxt
    raise ValueError(f"Instruction limit reached at {pc:#x}")


def compare(reference, generated, buffers):
    digest = hashlib.sha256()
    counts = Counter()
    for hart in range(32):
        expected = [r[1:] for r in trace(reference, hart, buffers)]
        actual = [r[1:] for r in trace(generated, hart, buffers)]
        if actual != expected:
            raise ValueError(f"Dispatch mismatch on hart {hart}")
        for f, x, y in actual:
            digest.update(struct.pack("<HHQQ", hart, f, x, y))
            counts[f] += 1
    return dict(
        stream_sha256=digest.hexdigest(),
        custom=sum(n for f, n in counts.items() if f < 128),
        system=sum(n for f, n in counts.items() if f >= 128),
        te=counts[8],
    )


def verify(path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest not in REFERENCES.values():
        raise ValueError("Expected an M2 MatMul 2048 or 4096 reference")
    n = next(n for n, value in REFERENCES.items() if value == digest)
    elf = inspect_file(path, hashes=True)[path.name]["elf"]
    start = elf["upload_file_offset"]
    reference = data[start : start + elf["upload_bytes"]]
    image, size = generate(n)
    return dict(
        reference_sha256=digest,
        reference_upload=elf["upload_sha256"],
        generated_upload=hashlib.sha256(image).hexdigest(),
        code_bytes=size,
        upload_bytes=len(image),
        harts=32,
        default=compare(reference, image, DEFAULT),
        relocated=compare(reference, image, RELOCATED),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    print(json.dumps(verify(parser.parse_args().reference), indent=2))
