"""Grouped attention on the XH2 vector processors, capacity 256.

Cache shape stays [256,2,256] in 32-bit words. Positions below START use
the original FP32 prefix in the first half. The upper half holds FP16
versions of every row, including that prefix. Eight tiles each use one
32 KiB bank pair. They partition keys by time and values by channel.

Queries and probabilities are rounded to FP16 for VP dot pairs. Each VP
result is an FP32 word padded to 64 bytes. The scalar path still computes
the softmax, and sums both 128-term partial products in FP32.
"""

from functools import lru_cache
from inference.xh2_te import _barrier
from inference.xh2_te_codegen import _issue, WORKSPACE_OFFSET, _jump
from inference.xh2_vector import _branch
from .qwen35_vp import _commands, _shl, _skip
from .qwen35_te import _half
from .qwen35_scores import (
    Q,
    KV,
    _paired_values,
    _append,
    _score_stripe,
    _group_scores,
    _ge,
)
from .qwen35_kernels import parallel, partition
from .qwen35_history import _pairs, _compress
from .xh2_scalar import Kernel, tensor
from .pointwise import exp_setup, exp_negative, exp_negative4
from .qwen35_wide import out4

START = 24
EARLY_START = 8
KEY_STRIDE = 2048 + 32768
VALUE_STRIDE = 4096 + KEY_STRIDE


def _begin(c):
    # x19 position, x28 hart, x27 tile, x9 lane. x15 is the aligned
    # tile cache, x17 the workspace supplied by the runtime.
    c.i("lw", 19, 12, 0)
    c.li(20, 256)
    c.i("ld", 17, 5, WORKSPACE_OFFSET)
    c.words.append((_branch(19, 20, 8) & ~(7 << 12)) | (6 << 12))
    end = len(c.words)
    c.words.append(0)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("srli", 27, 28, 2)
    _shl(c, 15, 27, 15)
    c.li(7, 262144)
    c.r("add", 15, 15, 7)
    c.r("add", 15, 15, 14)
    c.i("andi", 9, 28, 3)
    return end


@lru_cache(None)
def scores(*, early=False):
    c = Kernel(
        [tensor("q", Q), tensor("k", KV), tensor("position", (1,), "int32")],
        [tensor("scores", (8, 256)), tensor("keys", (256, 2, 256))],
    )
    end = _begin(c)
    # Each tile owns every fourth position for one KV head. Its four
    # harts append a contiguous 64-channel stripe to [half, time, channel].
    c.i("andi", 8, 27, 3)
    c.i("andi", 6, 19, 3)
    skip = len(c.words)
    c.words.append(0)
    c.i("srli", 7, 19, 2)
    _shl(c, 7, 7, 8)
    c.r("add", 22, 15, 7)
    c.i("srli", 7, 27, 2)
    _shl(c, 7, 7, 10)
    c.r("add", 20, 11, 7)
    _shl(c, 7, 9, 8)
    c.r("add", 20, 20, 7)
    c.i("andi", 7, 9, 1)
    _shl(c, 7, 7, 7)
    c.r("add", 22, 22, 7)
    c.i("srli", 7, 9, 1)
    _shl(c, 7, 7, 14)
    c.r("add", 22, 22, 7)
    with c.loop(6, 16):
        _pairs(c, 20, 8, 23)
        _compress(c, 22, 8)
        c.add(20, 16)
    c.words[skip] = _branch(8, 6, 4 * (len(c.words) - skip))
    c.li(7, EARLY_START if early else START)
    branch = len(c.words)
    c.words.append(0)
    _append(c, 11, 14)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    skip = _score_stripe(c, 256, tiled=False)
    _group_scores(c, 256, tiled=False)
    _ge(c, skip, 27, 19)
    done = len(c.words)
    c.words.append(0)
    _ge(c, branch, 19, 7)
    _query(c)
    c.words[end] = _jump(4 * (len(c.words) - end))
    c.words[done] = _jump(4 * (len(c.words) - done))
    return parallel(c, "qwen35_vp_scores", workspace=8 * KEY_STRIDE)


def _query(c):
    # One query per lane. Four queries times two channel halves.
    c.li(7, KEY_STRIDE)
    c.r("mul", 7, 27, 7)
    c.r("add", 17, 17, 7)
    c.i("srli", 7, 27, 2)
    _shl(c, 7, 7, 12)
    c.r("add", 10, 10, 7)
    c.r("add", 13, 13, 7)
    _shl(c, 7, 9, 10)
    c.r("add", 10, 10, 7)
    c.r("add", 13, 13, 7)
    _shl(c, 7, 8, 2)
    c.r("add", 13, 13, 7)
    _shl(c, 7, 9, 8)
    c.r("add", 22, 17, 7)
    with c.loop(6, 2):
        with c.loop(7, 32):
            _pairs(c, 10, 8, 23)
            _compress(c, 22, 8)
            c.add(10, 16)
        c.add(22, 768)
    c.words.extend(_issue(_barrier(), {}))
    c.r("sub", 19, 19, 8)
    c.i("srli", 19, 19, 2)
    c.add(19, 1)
    c.li(7, 2048)
    c.r("add", 16, 17, 7)
    skip = len(c.words)
    c.words.append(0)
    c.i("srli", 3, 15, 6)
    c.i("srli", 4, 17, 6)
    c.i("srli", 5, 16, 6)
    # Each of the four passes writes up to 64 pairs (8192 bytes).
    with c.loop(6, 2):
        with c.loop(27, 2):
            c.add(7, 7, 19)
            c.i("srli", 7, 7, 3)
            _commands(c, reuse=True)
            c.add(4, 8)
            c.add(5, 128)
        c.add(3, 256)
    c.words[skip] = _branch(9, 0, 4 * (len(c.words) - skip))
    c.words.extend(_issue(_barrier(), {}))
    c.i("csrrs", 9, 0, 0xCF2)
    c.i("andi", 9, 9, 3)
    c.i("andi", 7, 9, 1)
    _shl(c, 7, 7, 6)
    c.r("add", 16, 16, 7)
    c.i("srli", 7, 9, 1)
    _shl(c, 7, 7, 13)
    c.r("add", 16, 16, 7)
    c.li(7, 16384)
    c.r("add", 17, 16, 7)
    c.const(2, 1 / 16)
    with c.countdown(19):
        c.load(0, 16)
        c.load(1, 17)
        c.fp("add", 0, 0, 1)
        c.fp("mul", 0, 0, 2)
        c.store(0, 13)
        c.add(13, 16)
        c.add(16, 128)
        c.add(17, 128)


@lru_cache(None)
def values(*, early=False):
    c = Kernel(
        [
            tensor("scores", (8, 256)),
            tensor("v", KV),
            tensor("position", (1,), "int32"),
        ],
        [tensor("y", Q), tensor("values", (256, 2, 256))],
    )
    end = _begin(c)
    # Tile owns 64 channels. Lane owns 16 rows in [bank, channel, time].
    _shl(c, 29, 9, 12)
    c.r("add", 22, 15, 29)
    c.i("srli", 7, 19, 7)
    _shl(c, 7, 7, 14)
    c.r("add", 22, 22, 7)
    c.i("andi", 7, 19, 127)
    _shl(c, 7, 7, 1)
    c.r("add", 22, 22, 7)
    c.add(23, 0, 11)
    partition(c, 23, 64)
    with c.loop(6, 4):
        for i in range(4):
            c.load(i, 23, 4 * i)
        for i in range(4):
            _half(c, i, 22)
            c.add(22, 256)
        c.add(23, 16)
    c.li(7, EARLY_START if early else START)
    branch = len(c.words)
    c.words.append(0)
    _append(c, 11, 14)
    _paired_values(c, 256)
    done = len(c.words)
    c.words.append(0)
    _ge(c, branch, 19, 7)
    _project(c)
    c.words[end] = _jump(4 * (len(c.words) - end))
    c.words[done] = _jump(4 * (len(c.words) - done))
    return parallel(c, "qwen35_vp_values", workspace=8 * VALUE_STRIDE)


def _project(c):
    # x16 workspace tile, x17 softmax, x18 query base.
    c.i("srli", 27, 28, 2)
    c.li(7, VALUE_STRIDE)
    c.r("mul", 27, 27, 7)
    c.r("add", 16, 17, 27)
    c.i("andi", 9, 28, 3)
    _shl(c, 7, 9, 10)
    c.r("add", 17, 16, 7)
    c.i("srli", 27, 28, 4)
    _shl(c, 27, 27, 12)
    c.r("add", 10, 10, 27)
    c.r("add", 10, 10, 7)
    c.i("andi", 27, 28, 15)
    _shl(c, 27, 27, 6)
    c.r("add", 13, 13, 27)
    c.i("srli", 27, 28, 4)
    _shl(c, 27, 27, 12)
    c.r("add", 13, 13, 27)
    c.li(7, 4096)
    c.r("add", 18, 16, 7)
    c.const(0, 0)
    exp_setup(c)
    c.add(19, 1)
    c.add(12, 0, 15)
    _exponentials(c, 10, 17, 19)
    c.add(15, 0, 12)
    _shl(c, 7, 9, 8)
    c.r("add", 22, 18, 7)
    # Zero unused probability slots so future rows cannot contribute.
    with c.loop(6, 32):
        for off in (0, 1024):
            c.word((off >> 5) << 25 | 22 << 15 | 3 << 12 | 35, "sd")
        c.add(22, 8)
    c.add(22, -256)
    # Four probabilities per aligned write. The first bank contains
    # exactly 128 entries, so only the final group can have a tail.
    c.i("srli", 6, 19, 2)
    c.li(7, 32)
    with c.countdown(6):
        _pairs(c, 17, 8, 23)
        for i in range(4):
            c.fp("div", 8 + i, 8 + i, 13)
        _compress(c, 22, 8)
        c.add(17, 16)
        c.add(7, -1)
        c.words.append(_branch(7, 0, 8))
        c.add(22, 768)
    c.i("andi", 6, 19, 3)
    tail = len(c.words)
    c.words.append(0)
    with c.countdown(6):
        c.load(1, 17)
        c.fp("div", 1, 1, 13)
        _half(c, 1, 22)
        c.add(17, 4)
        c.add(22, 2)
    _skip(c, tail, 6)
    c.words.extend(_issue(_barrier(), {}))
    c.li(7, 2048)
    c.r("add", 16, 18, 7)
    skip = len(c.words)
    c.words.append(0)
    c.i("srli", 3, 15, 6)
    c.i("srli", 4, 18, 6)
    c.i("srli", 5, 16, 6)
    c.add(6, 127, 19)
    c.i("srli", 6, 6, 7)
    # For each active bank, reuse all 64 channel rows across two pairs.
    with c.countdown(6):
        c.li(27, 2)
        with c.countdown(27):
            _commands(c, channels=64, reuse=True)
            c.add(4, 8)
            c.add(5, 128)
        c.add(3, 256)
    c.words[skip] = _branch(9, 0, 4 * (len(c.words) - skip))
    c.words.extend(_issue(_barrier(), {}))
    c.i("csrrs", 9, 0, 0xCF2)
    c.i("andi", 9, 9, 3)
    _shl(c, 7, 9, 11)
    c.r("add", 16, 16, 7)
    c.li(7, 16384)
    c.r("add", 17, 16, 7)
    c.li(7, 129)
    with c.loop(6, 2):
        c.add(14, 1024, 13)
        with c.loop(5, 4):
            for i in range(4):
                c.load(i, 16, 128 * i)
                c.load(i + 4, 16, 128 * i + 64)
            two = len(c.words)
            c.words.append(0)
            for i in range(4):
                c.load(8 + i, 17, 128 * i)
                c.load(12 + i, 17, 128 * i + 64)
            for i in range(8):
                c.fp("add", i, i, 8 + i)
            c.words[two] = (_branch(19, 7, 4 * (len(c.words) - two)) & ~(7 << 12)) | (
                6 << 12
            )
            out4(c, 13, (0, 1, 2, 3))
            out4(c, 14, (4, 5, 6, 7))
            c.add(16, 512)
            c.add(17, 512)
        c.li(8, 6144)
        c.r("add", 16, 16, 8)
        c.r("add", 17, 17, 8)
        c.add(13, 1984)


def _exponentials(c, src, dst, length):
    """Compute four exponentials at a time, preserving the serial sum in f13."""
    c.add(26, 0, src)
    c.load(12, src)
    c.i("srli", 28, length, 2)
    with c.countdown(28):
        _pairs(c, 26, 8, 23)
        c.fp("max", 8, 8, 9)
        c.fp("max", 10, 10, 11)
        c.fp("max", 12, 12, 8)
        c.fp("max", 12, 12, 10)
        c.add(26, 16)
    c.i("andi", 28, length, 3)
    tail = len(c.words)
    c.words.append(0)
    with c.countdown(28):
        c.load(2, 26)
        c.fp("max", 12, 12, 2)
        c.add(26, 4)
    _skip(c, tail, 28)
    c.add(14, 0, src)
    c.add(15, 0, dst)
    c.fp("bits", 13, 0)
    c.i("srli", 28, length, 2)
    with c.countdown(28):
        _pairs(c, 14, 8, 23)
        for i in range(4):
            c.fp("sub", 8 + i, 8 + i, 12)
        exp_negative4(c)
        for i in range(4):
            c.fp("add", 13, 13, 8 + i)
        out4(c, 15, (8, 9, 10, 11))
        c.add(14, 16)
    c.i("andi", 28, length, 3)
    skip = len(c.words)
    c.words.append(0)
    with c.countdown(28):
        c.load(8, 14)
        c.fp("sub", 8, 8, 12)
        exp_negative(c)
        c.fp("add", 13, 13, 8)
        c.store(8, 15)
        c.add(14, 4)
        c.add(15, 4)
    _skip(c, skip, 28)
