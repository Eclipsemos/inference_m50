"""Lower the fixed XH2 tensor schedule to position-relative control code."""

from functools import lru_cache
import struct

from .xh2_isa import Instruction, PACKETS, F3, SYSTEM, decode
from .xh2_te import Address, schedule
from .xh2_vector import IO_OFFSET, _emit

WORKSPACE_OFFSET = 296
PAGE = 2048


def _jump(offset):
    if offset % 4 or not 0 < offset < 1 << 20:
        raise ValueError("Dispatch target out of range")
    word = (
        ((offset >> 1 & 1023) << 21)
        | ((offset >> 11 & 1) << 20)
        | (offset & 0xFF000)
        | 0x6F
    )
    if decode(word) != Instruction("jal", 0, imm=offset):
        raise ValueError("Jump round trip failed")
    return word


def _pool(plans):
    # One base register per 2 KiB page keeps constant loads in signed I range.
    constants = {}
    for plan in plans:
        for _, *args in plan:
            for arg in args:
                v = arg.addend if isinstance(arg, Address) else arg
                if v >= 2048:
                    constants.setdefault(v, len(constants) * 8)
    if len(constants) * 8 > 3 * PAGE:
        raise ValueError("Constant pool overflow")
    return constants


def _issue(plan, constants):
    # Each packet has at most eight inputs. Prepare all operands before issue.
    for key, *args in plan:
        if key in SYSTEM:
            yield key << 20 | 0x73
            continue
        registers = []
        for i, arg in enumerate(args):
            value = arg.addend if isinstance(arg, Address) else arg
            reg = 20 + i
            if value >= 2048:
                page, off = divmod(constants[value], PAGE)
                yield _emit(Instruction("ld", reg, 28 + page, None, off))
            elif value:
                yield _emit(Instruction("addi", reg, 0, None, value))
            else:
                reg = 0
            if isinstance(arg, Address):
                base = 14 + arg.index
                if reg:
                    yield _emit(Instruction("add", reg, base, reg))
                else:
                    reg = base
            registers.append(reg)
        for f in PACKETS[key]:
            a = registers.pop(0)
            b = registers.pop(0) if F3[f] == 3 else 0
            yield (f << 25) | (b << 20) | (a << 15) | (F3[f] << 12) | 0x7B
        if registers:
            raise ValueError("Excess packet operands")


@lru_cache(maxsize=1)
def generate():
    """Return (LOAD bytes, executable prefix size). No model or SDK input."""
    plans = [list(schedule(h)) for h in range(32)]
    constants = _pool(plans)
    prologue = [
        Instruction("csrrs", 5, 0, None, 0xCF3),
        Instruction("srli", 5, 5, None, 24),
        Instruction("ld", 6, 5, None, IO_OFFSET),
        *(Instruction("ld", 14 + i, 6, None, i * 8) for i in range(3)),
        Instruction("ld", 17, 5, None, WORKSPACE_OFFSET),
        *(Instruction("srli", r, r, None, 6) for r in range(14, 18)),
        Instruction("csrrs", 5, 0, None, 0xCF2),
        Instruction("andi", 5, 5, None, 31),
    ]
    words = list(map(_emit, prologue))
    bases = len(words)
    pages = (8 * len(constants) + PAGE - 1) // PAGE
    words.extend([0] * (2 * pages))
    # bne skips the following JAL. x5 contains the low five hart bits.
    dispatch = len(words)
    for hart in range(32):
        words.extend(
            [
                _emit(Instruction("addi", 6, 0, None, hart)),
                _emit(Instruction("bne", None, 5, 6, 8)),
                0,
            ]
        )
    for hart, plan in enumerate(plans):
        pos = dispatch + hart * 3 + 2
        words[pos] = _jump(4 * (len(words) - pos))
        words.extend(_issue(plan, constants))
    code_bytes = 4 * len(words)
    pool_start = (code_bytes + 7) & ~7
    for page in range(pages):
        pos = bases + 2 * page
        delta = pool_start + page * PAGE - 4 * pos
        hi = (delta + 2048) & ~4095
        reg = 28 + page
        words[pos] = hi | (reg << 7) | 0x17
        words[pos + 1] = _emit(Instruction("addi", reg, reg, None, delta - hi))
    code = struct.pack(f"<{len(words)}I", *words)
    pool = struct.pack(f"<{len(constants)}Q", *constants)
    return code + bytes(pool_start - code_bytes) + pool, code_bytes
