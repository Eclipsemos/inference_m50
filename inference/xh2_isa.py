"""Decode the observed 32-bit XH2 control stream. No SDK or execution required."""

from typing import NamedTuple


class Instruction(NamedTuple):
    op: str
    rd: int | None = None
    rs1: int | None = None
    rs2: int | None = None
    imm: int | None = None  # Signed byte displacement for branches, JAL and U types


def signed(n, bits):
    sign = 1 << (bits - 1)
    return (n ^ sign) - sign


_LOAD = ("lb", "lh", "lw", "ld", "lbu", "lhu", "lwu")
_BRANCH = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
_IMM = {0: "addi", 2: "slti", 3: "sltiu", 4: "xori", 6: "ori", 7: "andi"}
_REG = {
    (0, 0): "add",
    (0, 1): "sll",
    (0, 2): "slt",
    (0, 3): "sltu",
    (0, 4): "xor",
    (0, 5): "srl",
    (0, 6): "or",
    (0, 7): "and",
    (32, 0): "sub",
    (32, 5): "sra",
    (1, 0): "mul",
    (1, 3): "mulhu",
    (1, 4): "div",
    (1, 5): "divu",
}
_WORD = {
    (0, 0): "addw",
    (0, 1): "sllw",
    (0, 5): "srlw",
    (32, 0): "subw",
    (32, 5): "sraw",
    (1, 0): "mulw",
    (1, 4): "divw",
    (1, 5): "divuw",
    (1, 6): "remw",
    (1, 7): "remuw",
}

# (funct7, ...), in issue order. Keys are the last funct7 in each sequence.
PACKETS = {
    0: (2, 1, 0),
    4: (6, 5, 4),
    8: (10, 9, 8),
    20: (21, 20),
    28: (29, 28),
    32: (35, 34, 33, 32),
    40: (42, 41, 40),
    44: (45, 44),
    52: (52,),
    57: (58, 57),
    60: (60,),
    64: (64,),
    68: (70, 69, 68),
    72: (75, 74, 73, 72),
    84: (86, 85, 84),
    88: (91, 90, 89, 88),
    92: (92,),
    100: (102, 101, 100),
    104: (107, 106, 105, 104),
    116: (118, 117, 116),
    120: (123, 122, 121, 120),
}
# Only the short sequences actually observed in both Qwen kernels.
SHORT = {(end + 1, end) for end in (68, 84, 100, 116)}
for end in (72, 88, 104, 120):
    SHORT.update({(end + 2, end + 1, end), (end + 3, end + 2, end), (end + 2, end)})
F3 = {
    f: 2 if f in (42, 52, 58, 60, 64, 70, 86, 102, 118) else 3
    for seq in PACKETS.values()
    for f in seq
}
SYSTEM = {0xF00, 0xF20, 0xFC0, 0xFD0, 0xFF0}
_VECTOR = {
    (0, 7),
    (75, 6),
    (3, 4),
    (96, 7),
    (6, 7),
    (93, 6),
    (1, 3),
    (102, 7),
    (73, 1),
    (73, 5),
    (1, 1),
}
_FP = {
    (120, 0, 0),
    (114, 0, 0),
    (44, 7, 0),
    (34, 7, 0),
    (122, 0, 0),
    (32, 7, 2),
    (112, 0, 0),
}


def decode(x):
    """Return canonical fields, rejecting encodings outside the sample subset."""
    if not 0 <= x <= 0xFFFFFFFF:
        raise ValueError("Expected an unsigned 32-bit instruction")
    opcode, d, t = x & 127, x >> 7 & 31, x >> 12 & 7
    a, b, f = x >> 15 & 31, x >> 20 & 31, x >> 25
    imm = signed(x >> 20, 12)
    if opcode == 0x13 and t in _IMM:
        return Instruction(_IMM[t], d, a, None, imm)
    if opcode == 0x1B and t == 0:
        return Instruction("addiw", d, a, None, imm)
    if opcode in (0x13, 0x1B) and t in (1, 5):
        word = opcode == 0x1B
        if (not word or f % 2 == 0) and (f >> 1 == 0 or (t == 5 and f >> 1 == 16)):
            op = "slli" if t == 1 else ("srai" if f >> 1 else "srli")
            return Instruction(op + "w" * word, d, a, None, imm & (31 if word else 63))
    if opcode in (0x33, 0x3B):
        op = (_REG if opcode == 0x33 else _WORD).get((f, t))
        if op:
            return Instruction(op, d, a, b)
    if opcode in (0x17, 0x37):
        return Instruction(
            "lui" if opcode == 0x37 else "auipc",
            d,
            None,
            None,
            signed(x & 0xFFFFF000, 32),
        )
    if opcode == 3 and t < len(_LOAD):
        return Instruction(_LOAD[t], d, a, None, imm)
    if opcode == 0x23 and t < 4:
        return Instruction(
            ("sb", "sh", "sw", "sd")[t], None, a, b, signed((f << 5) | d, 12)
        )
    if opcode == 0x63 and t in _BRANCH:
        off = (x >> 31 << 12) | ((d & 1) << 11) | ((f & 63) << 5) | (d & 30)
        return Instruction(_BRANCH[t], None, a, b, signed(off, 13))
    if opcode == 0x6F:
        off = (
            (x >> 31 << 20)
            | (x & 0xFF000)
            | ((x >> 20 & 1) << 11)
            | ((x >> 21 & 1023) << 1)
        )
        return Instruction("jal", d, None, None, signed(off, 21))
    if opcode == 0x67 and t == 0:
        return Instruction("jalr", d, a, None, imm)
    if opcode == 0x73:
        if t in (1, 2):
            return Instruction("csrrw" if t == 1 else "csrrs", d, a, None, x >> 20)
        if x == 0x73:
            return Instruction("ecall")
        if not (d or a or t) and x >> 20 in SYSTEM:
            return Instruction("system_ext", imm=x >> 20)
    if x == 0x100F:
        return Instruction("fence.i")
    # Preserve the word for the less studied FP/vector families. No inferred
    # integer operands or propagated constants across these instructions.
    if opcode == 0x43 and t == 7 and (x >> 25) & 3 == 0:
        return Instruction("fp_raw", imm=x)  # fmadd.s with dynamic rounding
    if opcode == 0x53 and (
        (f, t, b) in _FP
        or (t == 7 and f in (0, 4, 8, 12, 104))
        or (f == 20 and t in (0, 1))
        or (f == 96 and t == 0 and b == 0)
    ):
        return Instruction("fp_raw", imm=x)
    if opcode == 0x57 and (f, t) in _VECTOR:
        return Instruction("vector_raw", imm=x)
    if opcode in (7, 0x27):
        if t == 2:
            return Instruction("fp_memory_raw", imm=x)
        if (f, t, b) in ((1, 6, 0), (1, 5, 0)) or (
            opcode == 0x27 and (f, t, b) == (1, 0, 8)
        ):
            return Instruction("vector_memory_raw", imm=x)
    if opcode == 0x7B and d == 0 and t == F3.get(f) and (t == 3 or b == 0):
        return Instruction("custom", None, a, b if t == 3 else None, f)
    raise ValueError(f"Unsupported instruction 0x{x:08x}")


def destination(pc, ins, previous):
    if ins.op in _BRANCH.values() or ins.op == "jal":
        return pc + ins.imm
    if (
        ins.op == "jalr"
        and previous
        and previous.op == "auipc"
        and previous.rd == ins.rs1
        and ins.rs1
    ):
        return (pc - 4 + previous.imm + ins.imm) & ~1
    return None


MASK = (1 << 64) - 1


def propagate(regs, pc, ins):
    """Local constant folding. Unmodelled writes and runtime inputs stay unknown."""
    op, d, a, b, v = ins
    if not d:
        return
    x, y = regs[a], regs[b]
    out = None
    if op == "lui":
        out = v
    elif op == "auipc":
        out = pc + v
    elif x is not None:
        if op == "addi":
            out = x + v
        elif op == "addiw":
            out = signed((x + v) & 0xFFFFFFFF, 32)
        elif op == "slli":
            out = x << v
        elif op == "srli":
            out = x >> v
        elif op == "ori":
            out = x | v
        elif op == "andi":
            out = x & v
        elif y is not None:
            if op == "add":
                out = x + y
            elif op == "or":
                out = x | y
            elif op == "sll":
                out = x << (y & 63)
    regs[d] = None if out is None else out & MASK
