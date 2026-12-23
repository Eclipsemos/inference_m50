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


def _score_block(c, n):
    # x9 counts remaining positions including the current column, x18 is
    # a four-position stride. The current key may still be in flight.
    for q in range(1, n):
        c.r("add", 14 + q, 13 + q, 18)
    # Only the last key in a block can be the live input.
    c.li(7, 4 * n - 3)
    c.words.append(_branch(9, 7, 8))
    c.add(13 + n, 0, 11)
    for q in range(n):
        c.fp("bits", q, 0)
    c.add(24, 0, 10)
    with c.loop(6, 32):
        for j in range(4):
            c.i("ld", 20 + j, 24, 8 * j)
        for j in range(4):
            c.i("ld", 27 + j, 14, 8 * j)
        for i in range(4):
            c.fp("bits", 4 + 2 * i, 20 + i)
            c.i("srli", 20 + i, 20 + i, 32)
            c.fp("bits", 5 + 2 * i, 20 + i)
        for q in range(n):
            r = 27 if not q % 2 else 20
            if q + 1 < n:
                for i in range(4):
                    c.i("ld", (20 if not q % 2 else 27) + i, 15 + q, 8 * i)
            f = 16 + 8 * (q % 2)
            for i in range(4):
                c.fp("bits", f + 2 * i, r + i)
                c.i("srli", r + i, r + i, 32)
                c.fp("bits", f + 1 + 2 * i, r + i)
            for i in range(8):
                c.fp("mul", f + i, 4 + i, f + i)
            # Interleave two reductions, keeping each FP32 sum in K order.
            if q % 2 or q + 1 == n:
                for i in range(8):
                    for lane in range(q % 2 + 1):
                        d = q - q % 2 + lane
                        c.fp("add", d, d, 16 + 8 * lane + i)
            c.add(14 + q, 32)
        c.add(24, 32)
    for q in range(n):
        c.fp("mul", q, q, 12)
    for q in range(n):
        c.store(q, 13, 16 * q)
    c.add(13, 16 * n)
    c.li(7, 8192 * n - 1024)
    c.r("add", 14, 14, 7)
    c.add(9, -4 * n)


def _group_scores(c):
    # Full groups of four, then the optional two- and one-position tails.
    for shift in (2, 1, 0):
        c.i("srli", 25, 8, shift)
        c.i("andi", 8, 8, (1 << shift) - 1)
        skip = len(c.words)
        c.words.append(0)
        with c.countdown(25):
            _score_block(c, 1 << shift)
        c.words[skip] = _branch(25, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)


def _paired_values(c, cap):
    """Each hart owns 16 V channels and accumulates two query heads at a time."""
    from inference.xh2_te import _barrier
    from inference.xh2_te_codegen import _issue
    from .qwen35_history import _unpack
    from .qwen35_wide import out4

    # One core per KV head. Each group of four harts computes its own
    # four probability rows so that only a tile barrier is needed.
    partition(c, 17, 4 * cap)
    _head(c, 11, 4, 1024)
    _head(c, 14, 4, 1024)
    _head(c, 13, 4, 4096)
    c.i("andi", 29, 28, 15)
    c.li(25, 64)
    c.r("mul", 29, 29, 25)
    for ptr in (11, 14, 13):
        c.r("add", ptr, ptr, 29)
    c.i("andi", 29, 28, 3)
    c.i("srli", 28, 28, 4)
    c.li(25, 4)
    c.r("mul", 28, 28, 25)
    c.r("add", 28, 28, 29)
    _head(c, 10, 0, 4 * cap)
    c.const(0, 0)
    exp_setup(c)
    c.add(19, 1)
    softmax_row(c, 10, 17, 19)
    c.words.extend(_issue(_barrier(), {}))

    # x17 points to the first probability row of this tile, x25 is its pitch.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 3)
    c.li(25, 4 * cap)
    c.r("mul", 29, 28, 25)
    c.r("sub", 17, 17, 29)
    c.li(7, 1)
    c.li(18, 2048)
    with c.loop(5, 2):
        with c.loop(8, 2):
            c.add(20, 0, 17)
            c.r("add", 21, 20, 25)
            c.add(24, 0, 14)
            for i in range(16):
                c.fp("bits", i, 0)
            c.add(9, 0, 19)
            with c.countdown(9):
                # Read current V directly, without waiting for cache writes.
                c.words.append(_branch(9, 7, 8))
                c.add(24, 0, 11)
                for j in range(4):
                    c.i("ld", 26 + j, 24, 8 * j)
                for j in range(2):
                    c.load(28 + j, 20 + j)
                    c.add(20 + j, 4)
                for k in range(2):
                    _unpack(c, 26 + 2 * k, 16)
                    for j in range(2):
                        for i in range(4):
                            c.fp("mul", 20 + i, 16 + i, 28 + j)
                        for i in range(4):
                            f = 8 * j + 4 * k + i
                            c.fp("add", f, f, 20 + i)
                c.r("add", 24, 24, 18)
            for j in range(2):
                c.add(6, 1024 * j, 13)
                for k in range(2):
                    start = 8 * j + 4 * k
                    out4(c, 6, range(start, start + 4))
            for ptr in (11, 14, 13):
                c.add(ptr, 32)
        c.add(13, 2048 - 64)
        for ptr in (11, 14):
            c.add(ptr, -64)
        c.r("add", 17, 17, 25)
        c.r("add", 17, 17, 25)


@lru_cache(None)
def scores(cap, *, grouped=False):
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
    if grouped:
        _group_scores(c)
    else:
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
def values(cap, *, grouped=False):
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
    if grouped:
        _paired_values(c, cap)
    else:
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


def upgrade(programs, capacity, *, grouped=False):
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
                Step(scores(capacity, grouped=grouped), (q, k, pos), (tmp, keys)),
                Step(values(capacity, grouped=grouped), (tmp, v, pos), (y, cache)),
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
