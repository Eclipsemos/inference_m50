"""Packed weight storage and two-row activation splitting on G32E8."""

from functools import lru_cache
import numpy as np

from .build_te import _matrix, build_shape
from .quant_linear import Weights
from .qwen35_kernels import parallel, partition
from .qwen35_te import concatenate
from .qwen35_te import N, GROUP, _float, _half, CHUNKS
from .xh2_scalar import Kernel, tensor


def quantize(w, bits):
    """Convert an [output,input] BF16 tile to signed groups along K."""
    if (
        w.ndim != 2
        or w.dtype != np.int16
        or not 0 < w.shape[0] <= N
        or w.shape[0] % 32
        or w.shape[1] not in (1024, 1536, 2048)
    ):
        raise ValueError("Invalid compact BF16 tile")
    return Weights.quantize((w.T.astype(np.int32) << 16).view(np.float32), bits, 32)


def expand_weight(w):
    """Build the resident B tile once. Physical padding is handled by the runtime."""
    n = len(w.packed)
    if (
        w.bits not in (4, 8)
        or w.group != 32
        or w.k not in (1024, 1536, 2048)
        or not 0 < n <= N
        or n % 32
        or w.packed.dtype != np.int8
        or w.scales.dtype != np.float32
        or w.packed.shape != (n, w.k // 32, 4 * w.bits)
        or w.scales.shape != w.packed.shape[:2]
        or not (w.scales > 0).all()
    ):
        raise ValueError("Invalid compact weight layout")
    out = w.dequantize().astype(np.float16)
    if not np.isfinite(out).all() or not np.isfinite(w.scales).all():
        raise ValueError("Non-finite compact tile")
    return out[None]


def _offset(c, ptr, row):
    if type(row) is not int or not 0 <= row < max(CHUNKS):
        raise ValueError("Invalid row")
    if row:
        c.li(6, row * 2 * N * 2)
        c.r("add", ptr, ptr, 6)


@lru_cache(None, typed=True)
def pack(k, start, *, row=0):
    width = min(N, k - start)
    if start < 0 or start % N or width not in (1024, 1536, 2048):
        raise ValueError("Invalid compact activation")
    c = Kernel([tensor("x", (1, k))], [_matrix("te_padded", N, (4, width))])
    _offset(c, 11, row)
    c.li(6, 4 * start)
    c.r("add", 10, 10, 6)
    partition(c, 11, GROUP * 2)
    c.li(6, N * 2)
    c.r("add", 12, 11, 6)
    # Clamp unused harts to the first group and write zero padding.
    c.li(6, 4 * GROUP)
    c.r("mul", 29, 28, 6)
    c.li(6, 4 * width)
    c.word(6 << 20 | 29 << 15 | 3 << 12 | 7 << 7 | 0x33, "sltu")
    c.r("mul", 29, 29, 7)
    c.r("add", 10, 10, 29)
    c.fp("float", 9, 7)
    c.const(0, 0)
    c.const(1, 2**-16)
    with c.loop(6, GROUP // 8):
        for j in range(8):
            c.load(2, 10, 4 * j)
            c.fp("max", 1, 1, 2)
            c.fp("sub", 2, 0, 2)
            c.fp("max", 1, 1, 2)
        c.add(10, 32)
    c.add(10, -4 * GROUP)
    c.const(2, 1 / 63)
    c.fp("mul", 1, 1, 2)
    c.word(112 << 25 | 1 << 15 | 7 << 7 | 83, "fp_raw")
    c.li(6, (1 << 23) - 1)
    c.r("add", 7, 7, 6)
    c.i("srli", 7, 7, 23)
    c.word(23 << 20 | 7 << 15 | 1 << 12 | 7 << 7 | 19, "slli")
    c.fp("bits", 1, 7)
    c.const(5, 64)
    c.const(6, 1)
    c.fp("div", 6, 6, 1)
    with c.loop(6, GROUP // 4):
        for j in range(4):
            c.load(2, 10, 4 * j)
            c.fp("mul", 2, 2, 9)
            c.fp("mul", 3, 2, 6)
            c.fp("int", 7, 3)
            c.fp("float", 3, 7)
            c.fp("mul", 3, 3, 1)
            c.fp("sub", 4, 2, 3)
            c.fp("mul", 4, 4, 5)
            for ptr, src in ((11, 3), (12, 4)):
                _half(c, src, ptr)
                c.add(ptr, 2)
        c.add(10, 16)
    return parallel(c, "compact_pack")


@lru_cache(None)
def product(k, n, chunk=1):
    if (
        k not in (1024, 1536, 2048)
        or not 0 < n <= N
        or n % 32
        or chunk not in (1, *CHUNKS)
    ):
        raise ValueError("Invalid compact product")
    # One token uses two rows. The existing narrow schedule starts at four.
    return build_shape(max(4, 2 * chunk), k, n, narrow=True)


@lru_cache(None, typed=True)
def reduce(n, count, *, row=0, residual=False):
    if not 0 < n <= N or n % 32 or count not in (1, 2, 3):
        raise ValueError("Invalid compact reduction")
    inputs = [_matrix(f"y{i}", N, (4, n)) for i in range(count)]
    if residual:
        inputs.append(tensor("residual", (1, n)))
    out = 10 + len(inputs)
    c = Kernel(inputs, [tensor("out", (1, n))])
    c.li(22, 2 * N)
    for i in range(count):
        _offset(c, 10 + i, row)
        partition(c, 10 + i, n // 32 * 2)
        c.r("add", 16 + i, 10 + i, 22)
    for ptr in range(10 + count, out + 1):
        partition(c, ptr, n // 32 * 4)
    c.const(6, 1 / 64)
    with c.loop(6, n // 32):
        for i in range(count):
            _float(c, 10 + i, 1)
            _float(c, 16 + i, 2)
            c.fp("mul", 2, 2, 6)
            c.fp("add", 2 if i else 0, 1, 2)
            if i:
                c.fp("add", 0, 0, 2)
            c.add(10 + i, 2)
            c.add(16 + i, 2)
        if residual:
            c.load(1, 10 + count)
            c.fp("add", 0, 1, 0)
            c.add(10 + count, 4)
        c.store(0, out)
        c.add(out, 4)
    return parallel(c, "compact_reduce")


def project(emit, weight, src, w, dst, shared, packed, bits):
    n, k = w.shape
    if k not in (1024, 2048, 3584, 6144) or n <= 0 or n % 32:
        raise ValueError("Unsupported compact projection")
    if (src, k) not in shared:
        shared[src, k] = [
            emit(pack(k, s), (src,), f"{dst}.ca{s}") for s in range(0, k, N)
        ]
    parts = []
    for r in range(0, n, N):
        m = min(n - r, N)
        terms = []
        for s, a in zip(range(0, k, N), shared[src, k], strict=True):
            key = f"{dst}.b{r}_{s}"
            wt = quantize(w[r : r + m, s : s + N], bits)
            packed[key] = wt
            weight(key, expand_weight(wt))
            terms.append(emit(product(wt.k, m), (a, key), f"{dst}.ct{r}_{s}"))
        name = dst if n <= N else f"{dst}.y{r}"
        parts.append((emit(reduce(m, len(terms)), terms, name), m))
    level = 0
    while len(parts) > 1:
        new = []
        for j in range(0, len(parts), 10):
            batch = parts[j : j + 10]
            if len(batch) == 1:
                new.extend(batch)
                continue
            args, sizes = zip(*batch)
            name = dst if len(parts) <= 10 else f"{dst}.join{level}_{j}"
            new.append((emit(concatenate(sizes), args, name), sum(sizes)))
        parts = new
        level += 1
    return dst
