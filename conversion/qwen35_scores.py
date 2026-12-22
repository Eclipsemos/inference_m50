"""Distribute each query head's positions across four harts before softmax."""

from dataclasses import replace
from functools import lru_cache

from inference.xh2_te_codegen import WORKSPACE_OFFSET
from inference.xh2_vector import _branch
from .block import Step
from .graph import plan
from .norms import softmax_row
from .pointwise import exp_setup
from .qwen35_attention import decode_attention
from .qwen35_kernels import parallel, partition
from .xh2_scalar import Kernel, tensor

Q = (1, 8, 256)
KV = (1, 2, 256)


def _guard(c, pos, cap):
    if type(cap) is not int or not 1 <= cap <= 32768:
        raise ValueError("Unsupported parallel KV capacity")
    c.i("lw", 19, pos, 0)
    c.li(20, cap)
    guard = len(c.words)
    c.words.append(0)
    return guard


def _ge(c, index, a, b):
    c.words[index] = (_branch(a, b, 4 * (len(c.words) - index)) & ~(7 << 12)) | (
        7 << 12
    )


def _append(c, src, dst):
    c.li(18, 2048)
    c.r("mul", 20, 18, 19)
    c.add(21, 0, src)
    c.r("add", 22, dst, 20)
    partition(c, 21, 64)
    partition(c, 22, 64)
    for j in range(8):
        c.i("ld", 23 + j, 21, 8 * j)
    for j in range(8):
        off = 8 * j
        c.word(
            (off >> 5) << 25
            | (23 + j) << 20
            | 22 << 15
            | 3 << 12
            | (off & 31) << 7
            | 35,
            "sd",
        )


def _head(c, ptr, shift, stride):
    c.i("srli", 29, 28, shift)
    c.li(25, stride)
    c.r("mul", 29, 29, 25)
    c.r("add", ptr, ptr, 29)


def _eight(c, ptr, f, x):
    for j in range(4):
        c.i("ld", x + j, ptr, 8 * j)
    for j in range(4):
        c.fp("bits", f + 2 * j, x + j)
        c.i("srli", x + j, x + j, 32)
        c.fp("bits", f + 2 * j + 1, x + j)


@lru_cache(None)
def scores(cap):
    c = Kernel(
        [tensor("q", Q), tensor("k", KV), tensor("position", (1,), "int32")],
        [tensor("scores", (8, cap)), tensor("keys", (cap, 2, 256))],
    )
    guard = _guard(c, 12, cap)
    _append(c, 11, 14)
    # x28 was scratch for the append.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    _head(c, 10, 2, 1024)
    _head(c, 13, 2, 4 * cap)
    _head(c, 11, 4, 1024)
    _head(c, 14, 4, 1024)
    c.i("andi", 27, 28, 3)
    c.add(19, 1)
    skip = len(c.words)
    c.words.append(0)
    c.r("mul", 20, 27, 18)
    c.r("add", 14, 14, 20)
    c.li(20, 4)
    c.r("mul", 20, 27, 20)
    c.r("add", 13, 13, 20)
    c.li(18, 8192)
    c.const(12, 1 / 16)
    c.r("sub", 9, 19, 27)
    c.add(8, 3, 9)
    c.i("srli", 8, 8, 2)
    c.li(7, 1)
    with c.countdown(8):
        c.add(24, 0, 10)
        c.add(26, 0, 14)
        # Read the current key directly, independent of peer cache writes.
        c.words.append(_branch(9, 7, 8))
        c.add(26, 0, 11)
        c.fp("bits", 1, 0)
        with c.loop(6, 32):
            _eight(c, 24, 2, 20)
            _eight(c, 26, 16, 27)
            for j in range(8):
                c.fp("mul", 2 + j, 2 + j, 16 + j)
            for j in range(8):
                c.fp("add", 1, 1, 2 + j)
            c.add(24, 32)
            c.add(26, 32)
        c.fp("mul", 1, 1, 12)
        c.store(1, 13)
        c.add(13, 16)
        c.r("add", 14, 14, 18)
        c.add(9, -4)
    _ge(c, skip, 27, 19)
    _ge(c, guard, 19, 20)
    return parallel(c, "qwen35_gqa_scores")


@lru_cache(None)
def values(cap):
    c = Kernel(
        [
            tensor("scores", (8, cap)),
            tensor("v", KV),
            tensor("position", (1,), "int32"),
        ],
        [tensor("y", Q), tensor("values", (cap, 2, 256))],
    )
    guard = _guard(c, 12, cap)
    c.i("ld", 17, 5, WORKSPACE_OFFSET)
    _append(c, 11, 14)
    partition(c, 13, 256)
    partition(c, 17, 4 * cap)
    _head(c, 10, 2, 4 * cap)
    _head(c, 11, 4, 1024)
    _head(c, 14, 4, 1024)
    c.i("andi", 29, 28, 3)
    c.li(25, 256)
    c.r("mul", 29, 29, 25)
    for ptr in (11, 14):
        c.r("add", ptr, ptr, 29)
    c.const(0, 0)
    exp_setup(c)
    c.add(19, 1)
    softmax_row(c, 10, 17, 19)
    c.li(7, 1)
    with c.loop(8, 4):
        c.add(23, 0, 17)
        c.add(24, 0, 14)
        for i in range(16):
            c.fp("bits", i, 0)
        c.add(9, 0, 19)
        with c.countdown(9):
            c.words.append(_branch(9, 7, 8))
            c.add(24, 0, 11)
            c.load(25, 23)
            for offset in (0, 8):
                _eight(c, 24, 16, 26)
                for j in range(8):
                    c.fp("mul", 16 + j, 16 + j, 25)
                for j in range(8):
                    c.fp("add", offset + j, offset + j, 16 + j)
                c.add(24, 32)
            c.add(23, 4)
            c.add(24, 1984)
        for i in range(16):
            c.store(i, 13, 4 * i)
        for ptr in (11, 13, 14):
            c.add(ptr, 64)
    _ge(c, guard, 19, 20)
    return parallel(c, "qwen35_gqa_values", workspace=32 * 4 * cap)


def upgrade(programs, capacity):
    p = programs[0]
    steps = []
    original = decode_attention(capacity)
    for s in p.steps:
        if s.data != original:
            steps.append(s)
            continue
        q, k, v, pos = s.inputs
        y, keys, cache = s.outputs
        tmp = y + ".scores"
        steps.extend(
            (
                Step(scores(capacity), (q, k, pos), (tmp, keys)),
                Step(values(capacity), (tmp, v, pos), (y, cache)),
            )
        )
    if len(steps) != len(p.steps) + 6:
        raise ValueError("Expected six parallel attention kernels")
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(layout[k] != p.plan[k] for k in ("feeds", "cache", "cache_bytes")):
        raise ValueError("Attention changed the state interface")
    return {0: replace(p, steps=steps, plan=layout)}
