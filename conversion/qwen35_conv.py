"""Consume three QKV projection results directly in the causal convolution."""

from functools import lru_cache
import numpy as np

from .qwen35_kernels import Kernel, partition, parallel, tensor
from .qwen35_te import N, _rows, _offset
from .qwen35_wide import _shift_history, out4
from .pointwise import activation4, exp_setup

SIZES = (N,) * 3


def packed_weights(w):
    """Keep the checkpoint's original BF16 bits, grouped by four channels."""
    if w.dtype != np.float32 or w.shape != (6144, 4) or np.any(w.view("u4") & 65535):
        raise ValueError("Expected exactly representable BF16 convolution weights")
    bits = (w.view("u4") >> 16).astype("i2")
    return bits.reshape(-1, 4, 4).swapaxes(1, 2).copy()


def _projection(c, ptr):
    # f16..25 hold activation constants. Reconstruct the four channels
    # using the same order as reduce4 and pack two pairs for the state shift.
    c.add(20, 0, ptr)
    c.li(22, 2 * N)
    for j in range(4):
        c.i("ld", 23 + j, 20, 0)
        if j < 3:
            c.r("add", 20, 20, 22)
    c.add(ptr, 8)
    for j, f in enumerate((1, 8, 12, 26)):
        for i in range(4):
            c.word(122 << 25 | (23 + i) << 15 | (f + i) << 7 | 83, "fp_raw")
            if j < 3:
                c.i("srli", 23 + i, 23 + i, 16)
    for f in (1, 8, 12, 26):
        for i in range(4):
            c.word(
                32 << 25 | 2 << 20 | (f + i) << 15 | 7 << 12 | (f + i) << 7 | 83,
                "fp_raw",
            )
    for op, b in (("mul", None), ("add", 2), ("add", 1), ("mul", None), ("add", 0)):
        for f in (1, 8, 12, 26):
            c.fp(op, f + 3, f + 3, 6 if b is None else f + b)
    for i, f in enumerate((4, 11, 15, 29)):
        c.word(112 << 25 | f << 15 | (23 + i) << 7 | 83, "fp_raw")
        c.word(32 << 20 | (23 + i) << 15 | 1 << 12 | (23 + i) << 7 | 19, "slli")
    for j in range(2):
        c.i("srli", 23 + 2 * j, 23 + 2 * j, 32)
        c.r("add", 20 + j, 23 + 2 * j, 24 + 2 * j)


@lru_cache(None, typed=True)
def projected_conv(*, row=0, chunk=1):
    c = Kernel(
        [
            *[_rows(f"y{i}", N, row, chunk) for i in range(3)],
            tensor("w", (1536, 4, 4), "int16"),
        ],
        [tensor("y", (1, 6144)), tensor("conv_state", (6144, 3))],
    )
    for j in range(3):
        _offset(c, 10 + j, row)
        partition(c, 10 + j, 128)
        c.add(3 + j, 0, 10 + j)
    for j, width in enumerate((8, 4, 12)):
        c.add(11 + j, 0, 13 + j)
        partition(c, 11 + j, width * 64)
    c.const(0, 0)
    c.const(6, 1 / 64)
    exp_setup(c)
    with c.loop(8, 3):
        with c.loop(7, 16):
            for j in range(6):
                c.i("ld", 14 + j, 13, 8 * j)
            _projection(c, 3)
            for j in range(2):
                _shift_history(c, start=14 + 3 * j, current=20 + j, offset=24 * j)
            for t in range(4):
                c.i("ld", 22 + t, 11, 8 * t)
            for t in range(4):
                for i in range(4):
                    index = 3 * i + t if t < 3 else 12 + i
                    reg = 14 + index // 2
                    if index % 2:
                        c.i("srli", 30, reg, 32)
                        reg = 30
                    c.fp("bits", 1 + i, reg)
                    # Expand the low BF16 halfword by zeroing the low 16
                    # bits of the FP32 register's bit pattern.
                    c.word(16 << 20 | (22 + t) << 15 | 1 << 12 | 31 << 7 | 19, "slli")
                    c.fp("bits", 8 + i, 31)
                    if i != 3:
                        c.i("srli", 22 + t, 22 + t, 16)
                for i in range(4):
                    c.fp("mul", 1 + i if t else 12 + i, 1 + i, 8 + i)
                if t:
                    for i in range(4):
                        c.fp("add", 12 + i, 12 + i, 1 + i)
            for i in range(4):
                c.fp("add", 12 + i, 12 + i, 0)
            activation4(c, "silu")
            out4(c, 12, (12, 13, 14, 15))
            c.add(11, 32)
            c.add(13, 48)
        # Rotate the input pointers to reuse the same loop for Q, K and V.
        c.add(3, 0, 4)
        c.add(4, 0, 5)
        for ptr, width in ((11, 8), (12, 4), (13, 12)):
            c.li(6, width * (N - 64))
            c.r("add", ptr, ptr, 6)
    return parallel(c, "qwen35_conv_silu")


def fuse(programs):
    """Run the convolution where its private QKV input was reconstructed."""
    from collections import Counter
    from dataclasses import replace
    from .graph import plan
    from .block import Step
    from .qwen35_wide import conv4, join

    p = programs[0]
    uses = Counter(x for s in p.steps for x in s.inputs)
    uses.update(p.outputs)
    source = {}
    changes = {}
    weights = p.constants.copy()
    skip = set()
    original = conv4()
    target = join(SIZES)
    for i, s in enumerate(p.steps):
        if s.data == target:
            source[s.outputs[0]] = i
        if s.data != original:
            continue
        x, key = s.inputs
        if x not in source or key not in weights or uses[x] != 1 or uses[key] != 1:
            continue
        j = source[x]
        parts = p.steps[j].inputs
        if not all(".te" in part for part in parts):
            continue
        try:
            weights[key] = packed_weights(weights[key])
        except ValueError:
            continue
        changes[j] = Step(projected_conv(), (*parts, key), s.outputs)
        skip.add(i)
    if not skip:
        return programs
    steps = [changes.get(i, s) for i, s in enumerate(p.steps) if i not in skip]
    layout = plan(
        steps, weights, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Projected convolution changed the graph interface")
    return {0: replace(p, steps=steps, constants=weights, plan=layout)}
