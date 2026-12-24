"""Parallel head normalization and fused QKV handling for Qwen3.5."""

from .qwen35_kernels import parallel, partition
from .xh2_scalar import Kernel, tensor


def _normalize(
    c,
    x,
    w,
    y,
    width,
    take,
    eps,
    *,
    paired=False,
    wide=False,
    unit=False,
    packed_qk=False,
    local_gate=False,
    local_k=False,
    private_half=False,
):
    # Duplicate the reduction for harts sharing a row. The order of the FP32
    # sum stays identical to the single-writer kernel, with no shared scratch.
    c.const(0, 0)
    c.const(4, 1 / width)
    c.const(5, eps)
    c.const(6, 1)
    c.add(21, 0, x)
    c.const(1, 0)
    if paired:
        from .qwen35_pairs import squared_sum

        if private_half:
            from .qwen35_te import PACK_SCRATCH
            from inference.xh2_vector import _branch

            if not local_gate or (width, take) != (128, 64):
                raise ValueError("Expected a private half of a 128-value gate")
            # normalized_gate leaves this hart's byte offset (0 or 256)
            # in x29. Select two sources but sum channels in original order.
            c.add(22, 256, 21)
            c.li(7, PACK_SCRATCH)
            c.words.append(_branch(29, 0, 12))
            c.add(21, 0, 7)
            c.words.append(_branch(0, 0, 8) & ~(1 << 12))
            c.add(22, 0, 7)
            with c.loop(8, 2):
                squared_sum(c, take)
                c.add(21, 0, 22)
        else:
            squared_sum(c, width)
    else:
        with c.loop(7, width // 8):
            for j in range(8):
                c.load(2, 21, 4 * j)
                c.fp("mul", 2, 2, 2)
                c.fp("add", 1, 1, 2)
            c.add(21, 32)
    c.fp("mul", 1, 1, 4)
    c.fp("add", 1, 1, 5)
    c.fp("sqrt", 1, 1)
    c.fp("div", 1, 6, 1)
    if take < width:
        c.i("csrrs", 28, 0, 0xCF2)
        c.i("andi", 28, 28, width // take - 1)
        c.li(29, 4 * take)
        c.r("mul", 29, 29, 28)
        # The second pass may overwrite this hart's private copy in place.
        if local_gate:
            from .qwen35_te import PACK_SCRATCH

            c.li(x, PACK_SCRATCH)
        for ptr in (w, y) if local_gate else (x, w, y):
            c.r("add", ptr, ptr, 29)
    if packed_qk:
        from .qwen35_vp import query_pointer
        from .qwen35_history import _compress

        query_pointer(c, adjacent=local_k)
    if wide:
        from .qwen35_history import _pairs
        from .qwen35_wide import out4

        if not paired or take % 4:
            raise ValueError("Wide normalization requires paired four-column groups")
        if unit:
            c.const(5, 128**-0.5)
        with c.loop(7, take // 4):
            _pairs(c, x, 8, 15)
            if not unit:
                _pairs(c, w, 12, 17)
            for j in range(4):
                c.fp("mul", 8 + j, 8 + j, 1)
            for j in range(4):
                c.fp("mul", 8 + j, 8 + j, 5 if unit else 12 + j)
            out4(c, y, (8, 9, 10, 11))
            if packed_qk:
                _compress(c, 3, 8, temp=20)
            c.add(x, 16)
            if not unit:
                c.add(w, 16)
        return
    with c.loop(7, take):
        c.load(2, x)
        c.load(3, w)
        c.fp("mul", 2, 2, 1)
        c.fp("mul", 2, 2, 3)
        c.store(2, y)
        for ptr in (x, w, y):
            c.add(ptr, 4)


def rms(shape, *, paired=False, wide=False):
    if shape not in ((1, 1024), (1, 2048), (16, 128), (1, 8, 256), (1, 2, 256)):
        raise ValueError("Unsupported parallel normalization shape")
    n = shape[-1]
    rows = shape[-2]
    c = Kernel([tensor("x", shape), tensor("weight", (n,))], [tensor("y", shape)])
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("srli", 28, 28, (32 // rows).bit_length() - 1)
    c.li(29, 4 * n)
    c.r("mul", 29, 29, 28)
    for ptr in (10, 12):
        c.r("add", ptr, ptr, 29)
    _normalize(c, 10, 11, 12, n, n * rows // 32, 1e-6, paired=paired, wide=wide)
    return parallel(c, "qwen35_rms_pairs" if paired else "qwen35_parallel_rms")


def qkv_norm(*, wide=False, unit=False):
    """Harts 0..15 process Q and 16..31 process K. All copy a stripe of V."""
    c = Kernel(
        [tensor("qkv", (1, 6144)), tensor("weight", (128,))],
        [tensor("q", (16, 128)), tensor("k", (16, 128)), tensor("v", (16, 128))],
    )
    c.li(15, 2 * 2048 * 4)
    c.r("add", 15, 15, 10)
    partition(c, 15, 256)
    partition(c, 14, 256)
    if unit:
        from .qwen35_kernels import _sd

        if not wide:
            raise ValueError("Fixed QK scale requires wide normalization")
        # All pointers except x10..15 are available during the V copy.
        for j in range(0, 32, 8):
            for i in range(8):
                c.i("ld", 16 + i, 15, 8 * (i + j))
            for i in range(8):
                _sd(c, 16 + i, 14, 8 * (i + j))
    elif wide:
        # Copy V with aligned integer transfers. x13 is still the K output
        # pointer, so select this hart's destination before squared_sum.
        for i in range(32):
            c.i("ld", 16, 15, 8 * i)
            off = 8 * i
            c.word(
                (off >> 5) << 25
                | 16 << 20
                | 14 << 15
                | 3 << 12
                | (off & 31) << 7
                | 0x23,
                "sd",
            )
    else:
        with c.loop(6, 64):
            c.load(2, 15)
            c.store(2, 14)
            c.add(15, 4)
            c.add(14, 4)
    partition(c, 10, 512)
    c.i("srli", 29, 28, 4)
    c.word(0x000E8463, "beq")
    c.add(12, 0, 13)
    c.i("andi", 28, 28, 15)
    c.li(29, 512)
    c.r("mul", 29, 29, 28)
    c.r("add", 12, 12, 29)
    _normalize(c, 10, 11, 12, 128, 128, 1e-6 / 128, paired=wide, wide=wide, unit=unit)
    return parallel(c, "qwen35_qkv_norm")
