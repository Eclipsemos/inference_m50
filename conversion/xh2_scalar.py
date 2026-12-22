"""Small straight-line assembler for generated XH2 single-writer HMM0 kernels."""

from contextlib import contextmanager
from math import prod
import struct

from inference.xh2_isa import decode, Instruction
from inference.xh2_vector import _emit, IO_OFFSET
from .build_generated import dims, package_io


def shape_size(shape, limit=2**27):
    if (
        not shape
        or any(type(n) is not int or n <= 0 for n in shape)
        or prod(shape) > limit
    ):
        raise ValueError(
            f"Expected a positive static shape of at most {limit} elements"
        )
    return prod(shape)


def tensor(name, shape, dtype="float32"):
    size = shape_size(shape, 2**29 if dtype == "int16" else 2**27)
    kind, width = {
        "float32": (8194, 4),
        "int32": (8192, 4),
        "int8": (2048, 1),
        "int16": (4096, 2),
    }[dtype]
    return {
        0: 5,
        1: kind,
        2: name,
        3: dims(shape),
        4: width * size,
        5: dims([width * prod(shape[i + 1 :]) for i in range(len(shape))]),
        6: dims([1] * len(shape)),
        8: 0,
    }


class Kernel:
    """Registers x10 onward contain the tensor pointers in descriptor order."""

    def __init__(self, inputs, outputs, *, pointers=tuple(range(10, 22))):
        self.inputs, self.outputs = inputs, outputs
        self.words = []
        count = len(inputs) + len(outputs)
        if (
            len(pointers) < count
            or len(set(pointers)) != len(pointers)
            or any(type(r) is not int or not 10 <= r <= 27 for r in pointers)
        ):
            raise ValueError("Invalid tensor pointer registers")
        self.i("csrrs", 5, 0, 0xCF3)
        self.i("srli", 5, 5, 24)
        self.i("ld", 6, 5, IO_OFFSET)
        for i in range(count):
            self.i("ld", pointers[i], 6, 8 * i)

    def i(self, op, d, a, value):
        self.words.append(_emit(Instruction(op, d, a, None, value)))

    def r(self, op, d, a, b):
        self.words.append(_emit(Instruction(op, d, a, b)))

    def add(self, d, value, src=None):
        self.i("addi", d, d if src is None else src, value)

    def li(self, d, value):
        if not -(1 << 31) <= value < 1 << 31:
            raise ValueError("Constant does not fit signed word")
        hi = (value + 2048) & ~4095
        if hi:
            self.word((hi & 0xFFFFF000) | d << 7 | 0x37, "lui")
        self.add(d, value - hi, d if hi else 0)

    def word(self, word, op):
        if decode(word).op != op:
            raise ValueError(f"Bad {op} encoding")
        self.words.append(word)

    def byte(self, d, base, off=0):
        self.word(off << 20 | base << 15 | d << 7 | 3, "lb")

    def store_word(self, src, base):
        self.words.append(_emit(Instruction("sw", None, base, src, 0)))

    def shift_right(self, d, src, bits):
        self.word((0x400 + bits) << 20 | src << 15 | 5 << 12 | d << 7 | 19, "srai")

    def load(self, d, base, off=0):
        self.word(off << 20 | base << 15 | 2 << 12 | d << 7 | 7, "fp_memory_raw")

    def store(self, src, base, off=0):
        self.word(
            (off >> 5) << 25
            | src << 20
            | base << 15
            | 2 << 12
            | (off & 31) << 7
            | 0x27,
            "fp_memory_raw",
        )

    def fma(self, d, a, b):
        """Accumulate a*b into d with one FP32 rounding."""
        if any(type(r) is not int or not 0 <= r < 32 for r in (d, a, b)):
            raise ValueError("Invalid FP register")
        self.word(d << 27 | b << 20 | a << 15 | 7 << 12 | d << 7 | 0x43, "fp_raw")

    def fp(self, op, d, a, b=0):
        f, t = {
            "add": (0, 7),
            "sub": (4, 7),
            "mul": (8, 7),
            "div": (12, 7),
            "sqrt": (44, 7),
            "min": (20, 0),
            "max": (20, 1),
            "float": (104, 7),
            "bits": (120, 0),
            "int": (96, 0),
        }[op]
        self.word(f << 25 | b << 20 | a << 15 | t << 12 | d << 7 | 0x53, "fp_raw")

    def const(self, reg, value):
        self.li(31, struct.unpack("<i", struct.pack("<f", value))[0])
        self.fp("bits", reg, 31)

    @contextmanager
    def loop(self, reg, n):
        if n < 1:
            raise ValueError("Empty device loop")
        self.li(reg, n)
        with self.countdown(reg):
            yield

    @contextmanager
    def countdown(self, reg):
        """Loop over a register that is known to hold a positive count."""
        start = len(self.words)
        yield
        self.add(reg, -1)
        self.words.append(
            _emit(Instruction("bne", None, reg, 0, 4 * (start - len(self.words))))
        )

    def build(self, name, workspace=0):
        head = [
            _emit(Instruction("csrrs", 5, 0, None, 0xCF2)),
            _emit(Instruction("andi", 5, 5, None, 15)),
            _emit(Instruction("bne", None, 5, 0, 4 * (len(self.words) + 1))),
        ]
        words = head + self.words + [0xFD000073, 0xFC000073]
        return package_io(
            name,
            struct.pack(f"<{len(words)}I", *words),
            self.inputs,
            self.outputs,
            workspace=workspace,
        )
