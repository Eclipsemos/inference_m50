"""Assemble XH2 W4A16, W8A16 and W16A16 single-row products with runtime weight bindings."""

from functools import lru_cache
import struct

from inference.xh2_te import Address
from inference.xh2_row import program
from inference.xh2_te_codegen import (
    PAGE,
    PAGE_REGS,
    IO_OFFSET,
    Instruction,
    _emit,
    _jump,
    _strided,
    _strided_pool,
)
from inference.xh2_vector import _branch
from .build_generated import package_io, dims
from .xh2_scalar import tensor


def offsets(columns, *, bits=8):
    # Byte offsets of W0, shared bias, E0, W1, E1, end.
    if (
        type(bits) is not int
        or bits not in (4, 8, 16)
        or (bits == 16 and columns != 2048)
        or type(columns) is not int
        or columns not in (2048, 16384)
    ):
        raise ValueError("Unsupported single-row width")
    n = columns // 2
    w = 128 * bits
    e = 32 if bits == 16 else 16
    return tuple(
        n * j for j in (0, w, w + 2, w + 2 + e, 2 * w + 2 + e, 2 * (w + e + 1))
    )


def _plan(hart, columns, bits):
    starts = offsets(columns, bits=bits)
    w, bias, exp = (
        (starts[0], starts[1], starts[2])
        if hart < 16
        else (starts[3], starts[1], starts[4])
    )

    def bind(v):
        if not isinstance(v, Address) or not v.index:
            return v
        if v.index == 4:
            return Address(2, v.addend)
        return Address(1, v.addend + (w, bias, exp)[v.index - 1] // 64)

    for row in program(hart, columns, bits=bits):
        yield tuple(map(bind, row))


@lru_cache(maxsize=4, typed=True)
def assemble(columns, *, bits=8):
    plans = [list(_plan(h, columns, bits)) for h in range(32)]
    pool = _strided_pool(plans)
    words = list(
        map(
            _emit,
            [
                Instruction("csrrs", 5, 0, None, 0xCF3),
                Instruction("srli", 5, 5, None, 24),
                Instruction("ld", 6, 5, None, IO_OFFSET),
                *(Instruction("ld", 14 + j, 6, None, j * 8) for j in range(3)),
                *(Instruction("srli", r, r, None, 6) for r in range(14, 17)),
                Instruction("csrrs", 5, 0, None, 0xCF2),
                Instruction("andi", 5, 5, None, 31),
            ],
        )
    )
    pages = (len(pool) * 8 + PAGE - 1) // PAGE
    bases = len(words)
    words.extend([0] * (2 * pages))
    dispatch = len(words)
    for h in range(32):
        words.extend([_emit(Instruction("addi", 6, 0, None, h)), _branch(5, 6, 8), 0])
    for h, plan in enumerate(plans):
        pos = dispatch + 3 * h + 2
        words[pos] = _jump(4 * (len(words) - pos))
        _strided(words, plan, pool)
    code_size = 4 * len(words)
    start = (code_size + 7) & ~7
    for page in range(pages):
        pos = bases + 2 * page
        delta = start + page * PAGE - 4 * pos
        hi = (delta + 2048) & ~4095
        reg = PAGE_REGS[page]
        words[pos] = hi | (reg << 7) | 0x17
        words[pos + 1] = _emit(Instruction("addi", reg, reg, None, delta - hi))
    code = struct.pack(f"<{len(words)}I", *words)
    return code + bytes(start - code_size) + struct.pack(
        f"<{len(pool)}Q", *pool
    ), code_size


def _row(key, width):
    t = tensor(key, (1, 1, width), "int16")
    t[1] = 4098
    t[6] = dims((1, 1, 256 if key == "x" else 128))
    return t


@lru_cache(maxsize=4, typed=True)
def product(columns, *, bits=8):
    image, code = assemble(columns, bits=bits)
    return package_io(
        f"xh2_row_w{bits}",
        image,
        [_row("x", 1024), tensor("w", (offsets(columns, bits=bits)[-1],), "int8")],
        [_row("y", columns)],
        cores=2,
        code_size=code,
    )
