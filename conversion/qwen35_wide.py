"""Wide XH2 reads for the four partial products of a Qwen projection."""

from dataclasses import replace
from functools import lru_cache
from .qwen35_te import _rows, _offset, N, reduce_join, reduce_tile
from .qwen35_kernels import partition, parallel
from .xh2_scalar import Kernel, tensor
from .graph import _layout


def reduce4(c, ptr):
    """Read four FP16 columns from each of the four rows, then reconstruct in FP32."""
    c.add(20, 0, ptr)
    for i in range(4):
        c.i("ld", 23 + i, 20, 0)
        if i < 3:
            c.r("add", 20, 20, 22)
    for j in range(4):
        for i in range(4):
            f = 8 + j * 4 + i
            c.word(122 << 25 | (23 + i) << 15 | f << 7 | 83, "fp_raw")
            if j < 3:
                c.i("srli", 23 + i, 23 + i, 16)
    for i in range(16):
        f = 8 + i
        c.word(32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw")
    for op, a, b in [
        ("mul", 3, None),
        ("add", 3, 2),
        ("add", 3, 1),
        ("mul", 3, None),
        ("add", 3, 0),
    ]:
        for j in range(4):
            f = 8 + j * 4
            c.fp(op, f + a, f + a, 6 if b is None else f + b)
    c.add(ptr, 8)


def out4(c, out, regs):
    """Store pairs in little-endian order. Clear sign extension from fmv.x.w."""
    for j in range(2):
        for k in range(2):
            c.word(112 << 25 | regs[2 * j + k] << 15 | (23 + k) << 7 | 83, "fp_raw")
            c.word(32 << 20 | (23 + k) << 15 | 1 << 12 | (23 + k) << 7 | 19, "slli")
        c.i("srli", 23, 23, 32)
        c.r("add", 23, 23, 24)
        c.word(23 << 20 | out << 15 | 3 << 12 | 8 * j << 7 | 0x23, "sd")
    c.add(out, 16)


@lru_cache(None, typed=True)
def join(sizes, *, row=0, chunk=1):
    if not 1 <= len(sizes) <= 8 or any(n <= 0 or n > N or n % 128 for n in sizes):
        raise ValueError("Invalid four-column join")
    c = Kernel(
        [_rows(f"y{i}", n, row, chunk) for i, n in enumerate(sizes)],
        [tensor("out", (1, sum(sizes)))],
    )
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    out = 10 + len(sizes)
    for i, n in enumerate(sizes):
        _offset(c, 10 + i, row)
        partition(c, 10 + i, n // 32 * 2)
        c.add(19, 0, out)
        partition(c, 19, n // 32 * 4)
        with c.loop(6, n // 128):
            reduce4(c, 10 + i)
            out4(c, 19, (11, 15, 19, 23))
        c.li(7, n * 4)
        c.r("add", out, out, 7)
    return parallel(c, "qwen35_te_reduce_join")


@lru_cache(None, typed=True)
def tile(n, count, *, residual=False, row=0, chunk=1):
    if not 0 < n <= N or n % 128 or count not in (1, 2, 3, 4, 6):
        raise ValueError("Invalid four-column tile")
    inputs = [_rows(f"y{i}", n, row, chunk) for i in range(count)]
    if residual:
        inputs.append(tensor("residual", (1, n)))
    out = 10 + len(inputs)
    c = Kernel(inputs, [tensor("out", (1, n))])
    for i in range(count):
        _offset(c, 10 + i, row)
        partition(c, 10 + i, n // 32 * 2)
    partition(c, 10 + count, n // 32 * 4)
    if residual:
        partition(c, out, n // 32 * 4)
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    with c.loop(6, n // 128):
        for j in range(4):
            c.const(j, 0)
        for i in range(count):
            reduce4(c, 10 + i)
            for j in range(4):
                c.fp("add", j, j, 11 + 4 * j)
        if residual:
            for j in range(4):
                c.load(8 + j, 10 + count, j * 4)
            for j in range(4):
                c.fp("add", j, 8 + j, j)
            c.add(10 + count, 16)
        out4(c, out, (0, 1, 2, 3))
    return parallel(c, "qwen35_te_reduce")


@lru_cache(maxsize=128)
def _rewrite(data):
    ins, outs = _layout(data)
    if not ins or ins[0][0] != "y0" or outs[0][0] != "out":
        return data
    residual = ins[-1][0] == "residual"
    sizes = tuple(t.shape[-1] for _, t in (ins[:-1] if residual else ins))
    if any(n % 128 for n in sizes):
        return data
    n = outs[0][1].shape[-1]
    if (
        len(sizes) > 1
        and sum(sizes) == n
        and not residual
        and data == reduce_join(sizes, chunk=1)
    ):
        new = join(sizes)
    elif (
        len(set(sizes)) == 1
        and n == sizes[0]
        and len(sizes) in (1, 2, 3, 4, 6)
        and data == reduce_tile(n, len(sizes), chunk=1, residual=residual)
    ):
        new = tile(n, len(sizes), residual=residual)
    else:
        return data
    if _layout(new) != [ins, outs]:
        raise ValueError("Changed projection layout")
    return new


def upgrade(programs):
    p = programs[0]
    steps = [
        replace(s, data=_rewrite(s.data))
        if any(".te" in name for name in s.inputs)
        else s
        for s in p.steps
    ]
    return {0: replace(p, steps=steps)}
