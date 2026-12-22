"""Fuse gate/up TE reconstruction, concatenation and SwiGLU in one HMM."""

from functools import lru_cache
from .build_te import _matrix
from .pointwise import activation_value, exp_setup, activation4
from .qwen35_kernels import parallel, partition
from .qwen35_te import _offset, _partial, N, ROWS
from .xh2_scalar import Kernel, tensor

# The reconstruction loop uses x20..22, partition and exp use x28..31.
POINTERS = (*range(10, 20), 23, 24, 25)
SHAPES = {3584: ((2048, 1536), 1), 6144: ((2048, 2048, 2048), 2)}


def _four(c, gate, up, out, n, interleaved):
    """Reconstruct four channels at a time, keeping exp constants in f16..25."""
    from .qwen35_wide import out4

    with c.loop(6, n // 128):
        for side, ptr in enumerate((gate, up)):
            c.add(20, 0, ptr)
            for i in range(4):
                c.i("ld", 23 + i, 20, 0)
                if i < 3:
                    c.r("add", 20, 20, 22)
            c.add(ptr, 8)
            for j in range(4):
                for i in range(4):
                    f = 8 + i
                    c.word(122 << 25 | (23 + i) << 15 | f << 7 | 83, "fp_raw")
                    if j < 3:
                        c.i("srli", 23 + i, 23 + i, 16)
                for f in range(8, 12):
                    c.word(
                        32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw"
                    )
                c.fp("mul", 11, 11, 6)
                c.fp("add", 11, 11, 10)
                c.fp("add", 11, 11, 9)
                c.fp("mul", 11, 11, 6)
                c.fp("add", 12 + j if side == 0 else 26 + j, 11, 8)
        if interleaved:
            activation4(c, "swiglu")
        else:
            for j in range(4):
                c.fp("max", 1, 12 + j, 12 + j)
                c.fp("max", 2, 26 + j, 26 + j)
                activation_value(c, "swiglu", register=True)
                c.fp("max", 12 + j, 3, 3)
        out4(c, out, (12, 13, 14, 15))


@lru_cache(None, typed=True)
def swiglu(width, *, row=0, chunk=1, wide=False, interleaved=False):
    """Reconstruct the gate and up values in FP registers in original K order."""
    if (
        (interleaved and not wide)
        or width not in SHAPES
        or type(chunk) is not int
        or chunk not in (1, 4, 8, 16)
        or type(row) is not int
        or not 0 <= row < chunk
    ):
        raise ValueError("Unsupported feedforward shape or row")
    sizes, terms = SHAPES[width]
    cols = [n for n in sizes for _ in range(terms)]
    inputs = [
        _matrix(f"part{i}", N, (ROWS * chunk, n), trim_rows=True)
        for i, n in enumerate(cols * 2)
    ]
    out = POINTERS[len(inputs)]
    c = Kernel(inputs, [tensor("ff", (1, width))], pointers=POINTERS)
    c.const(0, 0)
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    exp_setup(c)
    for i, n in enumerate(sizes):
        for side in range(2):
            for j in range(terms):
                ptr = POINTERS[side * len(cols) + i * terms + j]
                _offset(c, ptr, row)
                partition(c, ptr, n // 32 * 2)
        c.add(26, 0, out)
        partition(c, 26, n // 32 * 4)
        if wide:
            if terms != 1:
                raise ValueError("Wide SwiGLU requires a single K tile")
            c.add(19, 0, 26)
            _four(c, POINTERS[i], POINTERS[i + len(cols)], 19, n, interleaved)
        else:
            with c.loop(6, n // 32):
                for side, reg in enumerate((5, 7)):
                    if terms > 1:
                        c.const(reg, 0)
                    for j in range(terms):
                        _partial(c, POINTERS[side * len(cols) + i * terms + j])
                        if terms > 1:
                            c.fp("add", reg, reg, 4)
                        else:
                            c.fp("max", reg, 4, 4)
                c.fp("max", 1, 5, 5)
                c.fp("max", 2, 7, 7)
                activation_value(c, "swiglu", register=True)
                c.store(3, 26)
                c.add(26, 4)
        c.li(7, n * 4)
        c.r("add", out, out, 7)
    return parallel(c, "qwen35_te_swiglu")
