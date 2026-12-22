"""Fuse gate/up TE reconstruction, concatenation and SwiGLU in one HMM."""

from functools import lru_cache
from .build_te import _matrix
from .pointwise import activation_value, exp_setup
from .qwen35_kernels import parallel, partition
from .qwen35_te import _offset, _partial, N, ROWS
from .xh2_scalar import Kernel, tensor

# The reconstruction loop uses x20..22, partition and exp use x28..31.
POINTERS = (*range(10, 20), 23, 24, 25)
SHAPES = {3584: ((2048, 1536), 1), 6144: ((2048, 2048, 2048), 2)}


@lru_cache(None, typed=True)
def swiglu(width, *, row=0, chunk=1):
    """Reconstruct the gate and up values in FP registers in original K order."""
    if (
        width not in SHAPES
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
