"""FP32 RMSNorm, split-half rotary embeddings and last-axis Softmax."""

import math
import numpy as np

from .pointwise import exp_setup, exp_negative
from .xh2_scalar import Kernel, tensor, shape_size


def build_rms(shape, epsilon=1e-6):
    size = shape_size(shape)
    n = shape[-1]
    if not math.isfinite(epsilon) or not 1e-37 <= epsilon <= 1:
        raise ValueError("Invalid RMSNorm epsilon")
    c = Kernel([tensor("x", shape), tensor("weight", (n,))], [tensor("y", shape)])
    c.const(0, 0)
    c.const(4, 1 / n)
    c.const(5, epsilon)
    c.const(6, 1)
    with c.loop(6, size // n):
        c.add(13, 0, 10)
        c.add(14, 0, 11)
        c.fp("add", 1, 0, 0)
        with c.loop(7, n):
            c.load(2, 13)
            c.fp("mul", 2, 2, 2)
            c.fp("add", 1, 1, 2)
            c.add(13, 4)
        c.fp("mul", 1, 1, 4)
        c.fp("add", 1, 1, 5)
        c.fp("sqrt", 1, 1)
        c.fp("div", 1, 6, 1)
        with c.loop(7, n):
            c.load(2, 10)
            c.load(3, 14)
            c.fp("mul", 2, 2, 1)
            c.fp("mul", 2, 2, 3)
            c.store(2, 12)
            for p in (10, 14, 12):
                c.add(p, 4)
    return c.build("rmsnorm")


def rotary_table(tokens, dim, start=0, theta=10000.0):
    """Return [T,D/2,2] cosine/sine pairs. Adjacent rows advance one token."""
    shape_size((tokens, dim))
    if (
        type(start) is not int
        or start < 0
        or dim % 2
        or theta <= 0
        or not math.isfinite(theta)
    ):
        raise ValueError("Invalid rotary positions, dimension or theta")
    freq = theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
    phase = (start + np.arange(tokens, dtype=np.float64))[:, None] * freq
    return np.stack((np.cos(phase), np.sin(phase)), axis=-1).astype(np.float32)


def build_rope(tokens, heads, dim):
    shape = (tokens, heads, dim)
    shape_size(shape)
    if dim % 2:
        raise ValueError("RoPE needs an even head dimension")
    c = Kernel(
        [tensor("x", shape), tensor("phase", (tokens, dim // 2, 2))],
        [tensor("y", shape)],
    )
    c.li(17, 2 * dim)
    with c.loop(6, tokens):
        with c.loop(7, heads):
            c.add(13, 0, 11)
            c.r("add", 14, 10, 17)
            c.r("add", 15, 12, 17)
            with c.loop(8, dim // 2):
                c.load(1, 10)
                c.load(2, 14)
                c.load(3, 13)
                c.load(4, 13, 4)
                c.fp("mul", 5, 1, 3)
                c.fp("mul", 6, 2, 4)
                c.fp("sub", 5, 5, 6)
                c.store(5, 12)
                c.fp("mul", 5, 2, 3)
                c.fp("mul", 6, 1, 4)
                c.fp("add", 5, 5, 6)
                c.store(5, 15)
                c.add(13, 8)
                for p in (10, 12, 14, 15):
                    c.add(p, 4)
            c.add(10, 0, 14)
            c.add(12, 0, 15)
        c.add(11, 0, 13)
    return c.build("rope")


def softmax_row(c, src, dst, length):
    """Active prefix only, including in-place use. Preserves all three arguments.

    x26..x30 and f1..f11 are scratch. Requires f0=0 and exp_setup.
    """
    c.add(26, 0, src)
    c.load(1, src)
    c.add(28, 0, length)
    with c.countdown(28):
        c.load(2, 26)
        c.fp("max", 1, 1, 2)
        c.add(26, 4)
    c.add(26, 0, src)
    c.add(27, 0, dst)
    c.fp("add", 3, 0, 0)
    c.add(28, 0, length)
    with c.countdown(28):
        c.load(8, 26)
        c.fp("sub", 8, 8, 1)
        exp_negative(c)
        c.fp("add", 3, 3, 8)
        c.store(8, 27)
        c.add(26, 4)
        c.add(27, 4)
    c.add(27, 0, dst)
    c.add(28, 0, length)
    with c.countdown(28):
        c.load(2, 27)
        c.fp("div", 2, 2, 3)
        c.store(2, 27)
        c.add(27, 4)


def build_softmax(shape, *, causal=False):
    size = shape_size(shape)
    n = shape[-1]
    if causal and (len(shape) != 2 or shape[0] > n):
        raise ValueError("Causal scores require [queries,keys] and queries<=keys")
    rows = size // n
    c = Kernel([tensor("x", shape)], [tensor("y", shape)])
    exp_setup(c)
    c.const(0, 0)
    c.li(7, n - rows + 1 if causal else n)
    c.li(8, 4 * n)
    with c.loop(6, rows):
        if causal:
            c.add(13, 0, 11)
            with c.loop(9, n):
                c.store(0, 13)
                c.add(13, 4)
        softmax_row(c, 10, 11, 7)
        if causal:
            c.add(7, 1)
        for r in (10, 11):
            c.r("add", r, r, 8)
    return c.build("causal_softmax" if causal else "softmax")
