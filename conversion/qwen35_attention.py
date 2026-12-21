"""Parallel single-position GQA with direct reads of the current token."""

from functools import lru_cache

from inference.xh2_te_codegen import WORKSPACE_OFFSET
from inference.xh2_vector import _branch

from .norms import softmax_row
from .pointwise import exp_setup
from .qwen35_kernels import parallel, partition
from .xh2_scalar import Kernel, tensor


@lru_cache(None)
def decode_attention(capacity):
    """Four harts per query head. Never read a peer's just-appended KV row."""
    if type(capacity) is not int or not 1 <= capacity <= 32768:
        raise ValueError("Unsupported parallel KV capacity")
    q = (1, 8, 256)
    kv = (1, 2, 256)
    cache = (capacity, 2, 256)
    c = Kernel(
        [
            tensor("q", q),
            tensor("k", kv),
            tensor("v", kv),
            tensor("position", (1,), "int32"),
        ],
        [tensor("y", q), tensor("keys", cache), tensor("values", cache)],
    )
    c.i("ld", 17, 5, WORKSPACE_OFFSET)
    c.i("lw", 19, 13, 0)
    c.li(20, capacity)
    guard = len(c.words)
    c.words.append(0)
    # Each hart appends 16 floats to each cache at a disjoint offset.
    c.li(18, 2048)
    c.r("mul", 20, 18, 19)
    for src, dst in ((11, 15), (12, 16)):
        c.add(21, 0, src)
        c.r("add", 22, dst, 20)
        partition(c, 21, 64)
        partition(c, 22, 64)
        with c.loop(6, 16):
            c.load(1, 21)
            c.store(1, 22)
            c.add(21, 4)
            c.add(22, 4)
    partition(c, 14, 256)
    partition(c, 17, 4 * capacity)
    c.i("srli", 29, 28, 2)
    c.li(25, 1024)
    c.r("mul", 29, 29, 25)
    c.r("add", 10, 10, 29)
    c.i("srli", 29, 28, 4)
    c.r("mul", 29, 29, 25)
    for ptr in (11, 12, 15, 16):
        c.r("add", ptr, ptr, 29)
    c.i("andi", 29, 28, 3)
    c.li(25, 256)
    c.r("mul", 29, 29, 25)
    for ptr in (12, 16):
        c.r("add", ptr, ptr, 29)
    c.const(0, 0)
    c.const(12, 1 / 16)
    exp_setup(c)
    c.add(19, 1)
    c.add(9, 0, 19)
    c.add(23, 0, 17)
    c.add(22, 0, 15)
    c.li(7, 1)
    with c.countdown(9):
        c.words.append(_branch(9, 7, 8))
        c.add(22, 0, 11)
        c.add(24, 0, 10)
        c.add(26, 0, 22)
        c.fp("add", 1, 0, 0)
        with c.loop(8, 32):
            for i in range(8):
                c.load(2, 24, i * 4)
                c.load(3, 26, i * 4)
                c.fp("mul", 2, 2, 3)
                c.fp("add", 1, 1, 2)
            c.add(24, 32)
            c.add(26, 32)
        c.fp("mul", 1, 1, 12)
        c.store(1, 23)
        c.add(23, 4)
        c.r("add", 22, 22, 18)
    softmax_row(c, 17, 17, 19)
    # Accumulate eight adjacent channels per probability read.
    with c.loop(8, 8):
        c.add(23, 0, 17)
        c.add(24, 0, 16)
        for i in range(8):
            c.fp("add", 1 + i, 0, 0)
        c.add(9, 0, 19)
        with c.countdown(9):
            c.words.append(_branch(9, 7, 8))
            c.add(24, 0, 12)
            c.load(13, 23)
            for i in range(8):
                c.load(14, 24, 4 * i)
                c.fp("mul", 14, 13, 14)
                c.fp("add", 1 + i, 1 + i, 14)
            c.add(23, 4)
            c.r("add", 24, 24, 18)
        for i in range(8):
            c.store(1 + i, 14, 4 * i)
        for ptr in (12, 14, 16):
            c.add(ptr, 32)
    c.words[guard] = (_branch(19, 20, 4 * (len(c.words) - guard)) & ~(7 << 12)) | (
        7 << 12
    )
    return parallel(c, "qwen35_parallel_gqa", workspace=32 * 4 * capacity)
