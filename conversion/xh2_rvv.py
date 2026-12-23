"""XH2 scratchpad vector operations on 32 FP16 values per instruction."""

from inference.xh2_te_codegen import _issue
from inference.xh2_vector import _branch
from .qwen35_kernels import Kernel, parallel, partition, tensor
from .qwen35_vp import KEYS, SCORES, _begin_dma, _issue_regs


def _load16(c, dst, ptr):
    c.word(0x02005007 | ptr << 15 | dst << 7, "vector_memory_raw")


def _store16(c, src, ptr):
    c.word(0x02005027 | ptr << 15 | src << 7, "vector_memory_raw")


def _add(c, dst, a, b):
    c.word(0x02001057 | a << 20 | b << 15 | dst << 7, "vector_raw")


def _scale(c, v):
    c.word(0x92005057 | v << 20 | 6 << 15 | v << 7, "vector_raw")


def _row(c, size, rows):
    const, shape, load, finish = _begin_dma(c)
    load(4, KEYS, size * rows, 0xD2)
    # The DMA completion wait alone does not make its writes visible to RVV.
    c.words.extend(_issue([(0xFF0,)], {}))
    for j in range(rows):
        c.li(10 + j, KEYS * 16 + size * j)
    out = 10 + rows
    c.li(out, SCORES * 16)
    c.li(7, 32)
    if rows == 4:
        c.li(6, 0x2400)  # FP16 1/64
        c.word(0xF4030353, "fp_raw")  # fmv.h.x f6,x6
    with c.loop(6, size // 64):
        c.word(0x0083F057, "vector_raw")  # vsetvli zero,x7,e16,m1,tu,mu
        for j in range(rows):
            _load16(c, 8 + j, 10 + j)
        if rows == 1:
            c.word(0x928414D7, "vector_raw")  # vfmul.vv v9,v8,v8
            _add(c, 8, 8, 9)
        else:
            _scale(c, 11)
            _add(c, 10, 10, 11)
            _add(c, 9, 9, 10)
            _scale(c, 9)
            _add(c, 8, 8, 9)
        _store16(c, 8, out)
        for reg in range(10, out + 1):
            c.add(reg, 64)
    c.words.extend(_issue([(0xF00,)], {}))
    shape(size, 10)
    const(22, SCORES << 14)
    const(24, 0x1F80)
    const(25, 0x5400008E5 + (SCORES << 12))
    _issue_regs(c, 0, 21, 22, 23, 5, 24, 25)
    c.words.extend(_issue([(60, 0xE5)], {}))
    finish()


def vector_tile(rows):
    """One lane per tile. Exercise unary arithmetic or a four-row TE reduction."""
    if type(rows) is not int or rows not in (1, 4):
        raise ValueError("Expected one or four FP16 rows")
    size = 256
    c = Kernel([tensor("x", (8, rows, 128), "int16")], [tensor("y", (8, 128), "int16")])
    partition(c, 10, rows * size // 4)
    partition(c, 11, size // 4)
    c.i("srli", 4, 10, 6)
    c.i("srli", 5, 11, 6)
    c.i("andi", 27, 28, 3)
    skip = len(c.words)
    c.words.append(0)
    _row(c, size, rows)
    c.words[skip] = _branch(27, 0, 4 * (len(c.words) - skip))
    return parallel(c, "xh2_vector_tile")
