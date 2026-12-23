"""Coalesce adjacent FP32 values into aligned 64-bit accesses on XH2."""

from dataclasses import replace
import numpy as np
from . import qwen35_kernels as kernels
from .qwen35_fused import rms, qkv_norm
from .qwen35_kernels import parallel
from .graph import _layout


def squared_sum(c, width):
    """Accumulate in order. Preserve x10..12, the activation, weight and output."""
    with c.loop(7, width // 16):
        for i in range(8):
            c.i("ld", 13 + i, 21, 8 * i)
        for reg in range(13, 21):
            c.fp("bits", 2, reg)
            c.i("srli", reg, reg, 32)
            c.fp("bits", 3, reg)
            c.fp("mul", 2, 2, 2)
            c.fp("mul", 3, 3, 3)
            c.fp("add", 1, 1, 2)
            c.fp("add", 1, 1, 3)
        c.add(21, 64)


def delta(c):
    """Update four state rows, preserving the order of both K reductions."""
    with c.loop(6, 16):
        c.add(17, 0, 16)
        c.add(18, 0, 11)
        c.add(19, 0, 10)
        for v in range(4):
            c.const(4 + v, 0)
        for second in (False, True):
            if second:
                for v in range(4):
                    c.load(8, 12, 4 * v)
                    c.fp("sub", 4 + v, 8, 4 + v)
                    c.fp("mul", 4 + v, 4 + v, 2)
                    c.const(16 + v, 0)
                c.add(18, 0, 11)
                c.add(17, 0, 16)
            with c.loop(7, 32):
                # Keep the next four columns in x20..27, K in x28..29 and Q in x30..31.
                for i in range(2):
                    for v in range(4):
                        c.i("ld", 20 + i * 4 + v, 17, 512 * v + 8 * i)
                    c.i("ld", 28 + i, 18, 8 * i)
                    if second:
                        c.i("ld", 30 + i, 19, 8 * i)
                for j in range(4):

                    def take(f, x):
                        c.fp("bits", f, x)
                        if j % 2 == 0:
                            c.i("srli", x, x, 32)

                    take(8, 28 + j // 2)
                    if second:
                        take(9, 30 + j // 2)
                    for v in range(4):
                        take(12 + v, 20 + j // 2 * 4 + v)
                    for v in range(4):
                        c.fp("mul", 12 + v, 12 + v, 1)
                    if second:
                        for v in range(4):
                            c.fp("mul", 20 + v, 8, 4 + v)
                        for v in range(4):
                            c.fp("add", 12 + v, 12 + v, 20 + v)
                        # x5/x9/x13/x14 are dead after loading decay and beta.
                        for v in range(4):
                            x = 20 + j // 2 * 4 + v
                            tmp = (5, 9, 13, 14)[v]
                            t = 8 if j % 2 else tmp
                            c.word(112 << 25 | (12 + v) << 15 | t << 7 | 83, "fp_raw")
                            if j % 2:
                                c.word(
                                    32 << 20 | 8 << 15 | 1 << 12 | 8 << 7 | 19, "slli"
                                )
                                c.r("add", x, tmp, 8)
                                off = 512 * v + 4 * (j - 1)
                                c.word(
                                    (off >> 5) << 25
                                    | x << 20
                                    | 17 << 15
                                    | 3 << 12
                                    | (off & 31) << 7
                                    | 0x23,
                                    "sd",
                                )
                            else:
                                x = t
                                c.word(
                                    32 << 20 | x << 15 | 1 << 12 | x << 7 | 19, "slli"
                                )
                                c.i("srli", x, x, 32)
                    for v in range(4):
                        c.fp("mul", 12 + v, 12 + v, 9 if second else 8)
                    for v in range(4):
                        r = (16 if second else 4) + v
                        c.fp("add", r, r, 12 + v)
                c.add(17, 16)
                c.add(18, 16)
                if second:
                    c.add(19, 16)
        for v in range(4):
            c.fp("mul", 16 + v, 16 + v, 3)
            c.store(16 + v, 15, 4 * v)
        c.add(16, 1536, 17)
        c.add(15, 16)
        c.add(12, 16)
    return parallel(c, "qwen35_delta_pairs")


def upgrade(programs, *, wide_norm=False, unit_norm=True):
    p = programs[0]
    replacements = {
        kernels.recurrent(unroll=8, block=4): kernels.recurrent(
            unroll=8, block=4, paired=True
        )
    }
    if wide_norm:
        replacements[qkv_norm()] = qkv_norm(wide=True)
    for shape in [(1, 1024), (1, 2048), (16, 128), (1, 8, 256), (1, 2, 256)]:
        replacements[rms(shape)] = rms(shape, paired=True, wide=wide_norm)
    for old, new in replacements.items():
        if _layout(old) != _layout(new):
            raise ValueError("Paired kernel changed its ports")
    source = qkv_norm()
    fixed = qkv_norm(wide=True, unit=True) if wide_norm and unit_norm else None
    steps = []
    for s in p.steps:
        data = replacements.get(s.data)
        if fixed and s.data == source and len(s.inputs) == 2:
            weight = p.constants.get(s.inputs[1])
            if (
                weight is not None
                and weight.shape == (128,)
                and weight.dtype == np.float32
                and np.all(weight == np.float32(128**-0.5))
            ):
                data = fixed
        steps.append(replace(s, data=data) if data is not None else s)
    return {0: replace(p, steps=steps)}
