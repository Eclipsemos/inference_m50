"""Residual-split matrix-vector products on the XH2 G32E8 tensor engine."""

from functools import lru_cache
import numpy as np

from .build_te import _matrix, build_shape
from .qwen35_kernels import parallel, partition
from .xh2_scalar import Kernel, tensor
from inference.xh2_te import N

WIDTH = N // 2
GROUP = 64
ROWS = 4
CHUNK = 4
CHUNKS = (4, 8, 16)


# The XH2 startup code initializes each hart's private stack at 0x1007e00.
# Generated packing kernels are leaf routines with no stack frame. Reserve
# the last 64 FP32 values below the initial SP for one hart's activation.
STACK_TOP = 0x1007E00
PACK_SCRATCH = STACK_TOP - GROUP * 4
# The ring convolution uses 512 bytes for Q or K. Keep the V stripe below it.
VALUE_SCRATCH = STACK_TOP - (128 + GROUP) * 4


def _offset(c, ptr, row):
    if type(row) is not int or not 0 <= row < max(CHUNKS):
        raise ValueError("Invalid prefill row")
    if row:
        c.li(6, row * ROWS * N * 2)
        c.r("add", ptr, ptr, 6)


def split_weights(w):
    """Pack a BF16 [output,input] tile as consecutive primary and residual columns."""
    n, k = w.shape
    if not (0 < n <= N and 0 < k <= WIDTH and k % GROUP == 0 and w.dtype == np.int16):
        raise ValueError("Invalid TE weight tile")
    v = (w.astype(np.int32) << 16).view(np.float32).reshape(n, -1, GROUP)
    peak = np.max(np.abs(v), axis=-1, keepdims=True)
    scale = np.exp2(np.ceil(np.log2(np.maximum(peak, 2.0**-16) / 63)))
    hi = np.rint(v / scale) * scale
    packed = np.zeros((n, N), np.float16)
    packed[:, :k] = hi.reshape(n, k)
    packed[:, WIDTH : WIDTH + k] = ((v - hi) * 64).reshape(n, k)
    if not np.isfinite(packed).all():
        raise ValueError("Non-finite FP16 tile")
    return packed.T[None]


def _half(c, src, ptr):
    # fcvt.h.s, fmv.x.h, sh
    c.word(34 << 25 | src << 15 | 7 << 12 | 8 << 7 | 83, "fp_raw")
    c.word(114 << 25 | 8 << 15 | 21 << 7 | 83, "fp_raw")
    c.word(21 << 20 | ptr << 15 | 1 << 12 | 35, "sh")


def _float(c, ptr, f):
    # lhu, fmv.h.x, fcvt.s.h
    c.word(ptr << 15 | 5 << 12 | 21 << 7 | 3, "lhu")
    c.word(122 << 25 | 21 << 15 | f << 7 | 83, "fp_raw")
    c.word(32 << 25 | 2 << 20 | f << 15 | 7 << 12 | f << 7 | 83, "fp_raw")


def _rows(name, n, row, chunk, *, two_rows=False, scaled_rows=False):
    if scaled_rows and not two_rows:
        raise ValueError("Rescaled weights need folded rows")
    if two_rows:
        if not name.startswith("te_padded") or (
            not scaled_rows and (row or chunk != 1)
        ):
            raise ValueError("Expected a folded padded output")
        name = name.replace("te_padded", "te_folded")
    if chunk is None:
        return _matrix(name, N, (ROWS, n))
    if (
        type(chunk) is not int
        or chunk not in (1, *CHUNKS)
        or type(row) is not int
        or not 0 <= row < chunk
    ):
        raise ValueError("Invalid physical row extent")
    return _matrix(name, N, (ROWS * chunk, n), trim_rows=True)


def _peak(c):
    """Read eight FP32 values per pass, with independent maxima in f10..17."""
    for i in range(8):
        c.fp("max", 10 + i, 1, 1)
    with c.loop(6, GROUP // 8):
        for i in range(4):
            c.i("ld", 22 + i, 10, 8 * i)
        for i in range(4):
            c.fp("bits", 18 + 2 * i, 22 + i)
            c.i("srli", 22 + i, 22 + i, 32)
            c.fp("bits", 19 + 2 * i, 22 + i)
        for i in range(8):
            f = 18 + i
            c.fp("max", 10 + i, 10 + i, f)
            c.fp("sub", f, 0, f)
        for i in range(8):
            c.fp("max", 10 + i, 10 + i, 18 + i)
        c.add(10, 32)
    for n in (4, 2, 1):
        for i in range(n):
            c.fp("max", 10 + i, 10 + i, 10 + i + n)
    c.fp("max", 1, 10, 10)


def _store_halves(c, first, stores):
    for j in range(8):
        c.word(34 << 25 | (first + j) << 15 | 7 << 12 | (first + j) << 7 | 83, "fp_raw")
    for j in range(8):
        c.word(114 << 25 | (first + j) << 15 | (22 + j) << 7 | 83, "fp_raw")
    # Clear sign extension of each fmv.x.h before combining four halves.
    for j in range(8):
        x = 22 + j
        c.word(48 << 20 | x << 15 | 1 << 12 | x << 7 | 19, "slli")
    for j in range(8):
        if j % 4 != 3:
            c.i("srli", 22 + j, 22 + j, 48 - 16 * (j % 4))
    for base in (22, 26):
        c.r("add", base, base, base + 1)
        c.r("add", base + 2, base + 2, base + 3)
        c.r("add", base, base, base + 2)
    for ptr, base in stores:
        c.word(base << 20 | ptr << 15 | 3 << 12 | 35, "sd")
        c.add(ptr, 8)


def _stripe_pointers(c, *, single=False, two_rows=False):
    """Address the two K halves independently. x11 already points to row zero."""
    if two_rows and single:
        raise ValueError("Cannot fold a combined projection")
    offsets = (2, 1, 3) if two_rows else (2,) if single else (2, 5, 7)
    for reg, offset in zip((13, 16, 18), offsets):
        c.li(6, offset * WIDTH * 2)
        c.r("add", reg, 11, 6)


def _stripes(c, count=WIDTH // 32, *, single=False, two_rows=False, scaled_rows=False):
    """Fold the weight correction into two rows, optionally sharing both halves."""
    if scaled_rows:
        # B = [4w, s/16]. Split x/4 on a grid four times finer so that
        # both halves use the same FP16 values, including masked lanes.
        c.const(7, 1 / 4)
        c.fp("mul", 9, 9, 7)
        c.fp("mul", 1, 1, 7)
        c.const(7, 4)
        c.fp("mul", 6, 6, 7)
    elif two_rows:
        c.const(7, 1 / 64)
    with c.loop(6, count // 4):
        for j in range(2):
            c.i("ld", 22 + j, 10, 8 * j)
        for j in range(2):
            c.fp("bits", 10 + 2 * j, 22 + j)
            c.i("srli", 22 + j, 22 + j, 32)
            c.fp("bits", 11 + 2 * j, 22 + j)
        for j in range(4):
            c.fp("mul", 10 + j, 10 + j, 9)
        for j in range(4):
            c.fp("mul", 14 + j, 10 + j, 6)
        for j in range(4):
            c.fp("int", 22 + j, 14 + j)
        for j in range(4):
            c.fp("float", 14 + j, 22 + j)
        for j in range(4):
            c.fp("mul", 14 + j, 14 + j, 1)
        for j in range(4):
            c.fp("sub", 10 + j, 10 + j, 14 + j)
        for j in range(4):
            c.fp("mul", 10 + j, 10 + j, 5)
        primary = ((11, 26), (13, 22))
        other = ((16, 26), (18, 22))
        if two_rows and not scaled_rows:
            for j in range(8):
                c.fp("mul", 18 + j, 10 + j, 7)
            _store_halves(c, 10, primary)
            _store_halves(c, 18, other)
        else:
            _store_halves(c, 10, primary if single else primary + other)
        c.add(10, 16)


@lru_cache(None, typed=True)
def pack(
    k, start, *, row=0, rendezvous=True, sparse_write=False, chunk=None, wide=False
):
    """Overwrite four rows in an otherwise zero tile. Two harts share each scale."""
    width = min(WIDTH, k - start)
    if start % WIDTH or start < 0 or width not in (512, 1024):
        raise ValueError("Invalid TE activation tile")
    c = Kernel([tensor("x", (1, k))], [_rows("te_padded", N, row, chunk)])
    _pack_tile(c, width, start, row, sparse_write, chunk, wide)
    return parallel(c, "qwen35_te_pack", rendezvous=rendezvous)


@lru_cache(None, typed=True)
def pack_down(*, row=0, chunk=1):
    """Pack the four disjoint MLP tiles, synchronizing after the last write."""
    ports = [
        _rows("te_padded" if i == 0 else f"te_padded_{i}", N, row, chunk)
        for i in range(4)
    ]
    c = Kernel([tensor("x", (1, 3584))], ports, pointers=(10, 11, 19, 20, 21))
    # x5 is dead after the IO lookup. The stripe loop uses x10..18 and x22..29.
    c.add(5, 0, 10)
    for i, ptr in enumerate((11, 19, 20, 21)):
        if i:
            c.add(10, 0, 5)
            c.add(11, 0, ptr)
        _pack_tile(c, min(WIDTH, 3584 - WIDTH * i), WIDTH * i, row, True, chunk, True)
    return parallel(c, "qwen35_te_pack")


def _pack_tile(c, width, start, row, sparse_write, chunk, wide):
    _offset(c, 11, row)
    c.li(6, 4 * start)
    c.r("add", 10, 10, 6)
    # Always initialize all four rows, including the half not selected by each row.
    partition(c, 11, WIDTH // 32 * 2)
    for j in range(1, 8):
        c.li(6, j * WIDTH * 2)
        c.r("add", 11 + j, 11, 6)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("srli", 29, 28, 1)
    c.li(6, 4 * GROUP)
    c.r("mul", 29, 29, 6)
    c.r("add", 10, 10, 29)
    # The last half-width tile has 16 inactive harts. Clamp their input base
    # to a valid group and multiply by zero before splitting.
    c.li(6, 4 * (width - GROUP))
    c.word(29 << 20 | 6 << 15 | 3 << 12 | 7 << 7 | 0x33, "sltu")
    c.r("mul", 6, 29, 7)
    c.r("sub", 10, 10, 6)
    c.li(6, 1)
    c.r("sub", 7, 6, 7)
    c.fp("float", 9, 7)
    c.const(0, 0)
    c.const(1, 2**-16)
    if wide:
        if not sparse_write or chunk is None:
            raise ValueError("Wide packing requires a dedicated short slot")
        _peak(c)
    else:
        unroll = 8 if sparse_write else 1
        with c.loop(6, GROUP // unroll):
            for j in range(unroll):
                c.load(2, 10, 4 * j)
                c.fp("max", 1, 1, 2)
                c.fp("sub", 2, 0, 2)
                c.fp("max", 1, 1, 2)
            c.add(10, 4 * unroll)
    c.add(10, -4 * GROUP)
    c.i("andi", 28, 28, 1)
    c.li(6, 2 * GROUP)
    c.r("mul", 28, 28, 6)
    c.r("add", 10, 10, 28)
    _split_scale(c, sparse_write)
    if wide:
        _stripes(c)
        return
    with c.loop(6, WIDTH // 32):
        c.load(2, 10)
        c.fp("mul", 2, 2, 9)
        if sparse_write:
            c.fp("mul", 3, 2, 6)
        else:
            c.fp("div", 3, 2, 1)
        c.fp("int", 7, 3)
        c.fp("float", 3, 7)
        c.fp("mul", 3, 3, 1)
        c.fp("sub", 4, 2, 3)
        c.fp("mul", 4, 4, 5)
        for ptr, src in enumerate((3, 0, 4, 0, 0, 3, 0, 4), 11):
            # These four stripes stay zero throughout a dedicated padded slot.
            if sparse_write and not src:
                continue
            _half(c, src, ptr)
            c.add(ptr, 2)
        c.add(10, 4)


def _split_scale(c, sparse_write):
    # Round peak / 63 up to a power of two in FP32.
    c.const(2, 1 / 63)
    c.fp("mul", 1, 1, 2)
    c.word(112 << 25 | 1 << 15 | 7 << 7 | 83, "fp_raw")
    c.li(6, (1 << 23) - 1)
    c.r("add", 7, 7, 6)
    c.i("srli", 7, 7, 23)
    c.word(23 << 20 | 7 << 15 | 1 << 12 | 7 << 7 | 19, "slli")
    c.fp("bits", 1, 7)
    c.const(5, 64)
    if sparse_write:
        c.const(6, 1)
        c.fp("div", 6, 6, 1)


def _partial(c, ptr):
    c.add(20, 0, ptr)
    for j in range(1, 5):
        _float(c, 20, j)
        c.r("add", 20, 20, 22)
    c.fp("mul", 4, 4, 6)
    c.fp("add", 4, 4, 3)
    c.fp("add", 4, 4, 2)
    c.fp("mul", 4, 4, 6)
    c.fp("add", 4, 4, 1)
    c.add(ptr, 2)


@lru_cache(None, typed=True)
def reduce_tile(n, count, *, row=0, rendezvous=True, residual=False, chunk=None):
    if not 0 < n <= N or n % 32 or count not in (1, 2, 3, 4, 6):
        raise ValueError("Invalid TE reduction")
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
    with c.loop(6, n // 32):
        c.const(0, 0)
        for i in range(count):
            _partial(c, 10 + i)
            c.fp("add", 0, 0, 4)
        if residual:
            c.load(1, 10 + count)
            c.fp("add", 0, 1, 0)
            c.add(10 + count, 4)
        c.store(0, out)
        c.add(out, 4)
    return parallel(c, "qwen35_te_reduce", rendezvous=rendezvous)


@lru_cache(None)
def concatenate(sizes):
    if not 2 <= len(sizes) <= 10 or any(n <= 0 or n % 32 for n in sizes):
        raise ValueError("Invalid TE output tiles")
    c = Kernel(
        [tensor(f"x{i}", (1, n)) for i, n in enumerate(sizes)],
        [tensor("out", (1, sum(sizes)))],
    )
    for i, n in enumerate(sizes):
        partition(c, 10 + i, n // 32 * 4)
        c.add(22, 0, 10 + len(sizes))
        partition(c, 22, n // 32 * 4)
        with c.loop(6, n // 32):
            c.load(0, 10 + i)
            c.store(0, 22)
            c.add(10 + i, 4)
            c.add(22, 4)
        c.li(6, n * 4)
        c.r("add", 10 + len(sizes), 10 + len(sizes), 6)
    return parallel(c, "qwen35_te_join")


@lru_cache(None)
def matmul(n, *, narrow=False):
    return build_shape(ROWS, N, n, narrow=narrow)


def project(emit, weight, src, w, dst, *, shared=None):
    """Split K into 1024 values and N into 2048 outputs per physical product."""
    n, k = w.shape
    if k not in (1024, 2048, 3584, 6144) or n % 32 or n <= 0:
        raise ValueError("Unexpected projection shape")
    if shared is not None and (src, k) in shared:
        tiles = shared[src, k]
    else:
        tiles = [emit(pack(k, s), (src,), f"{dst}.a{s}") for s in range(0, k, WIDTH)]
        if shared is not None:
            shared[src, k] = tiles
    parts = []
    pending = []
    for r in range(0, n, N):
        m = min(N, n - r)
        partial = []
        for j, a in enumerate(tiles):
            s = j * WIDTH
            key = f"{dst}.b{r}_{s}"
            b = weight(key, split_weights(w[r : r + m, s : s + WIDTH]))
            partial.append(emit(matmul(m), (a, b), f"{dst}.te{r}_{s}"))
        if shared is not None and n > N and len(tiles) == 1:
            pending.append((partial[0], m))
            if len(pending) < 8 and r + m < n:
                continue
            args, sizes = zip(*pending)
            name = dst if n <= 8 * N else f"{dst}.y{r}"
            parts.append((emit(reduce_join(sizes), args, name), sum(sizes)))
            pending.clear()
            continue
        name = dst if n <= N else f"{dst}.y{r}"
        parts.append((emit(reduce_tile(m, len(tiles)), partial, name), m))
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


@lru_cache(None, typed=True)
def reduce_join(sizes, *, row=0, rendezvous=True, chunk=None):
    """Reduce up to eight adjacent products directly into the final FP32 rows."""
    if not 1 <= len(sizes) <= 8 or any(not 0 < n <= N or n % 32 for n in sizes):
        raise ValueError("Invalid TE reduction sizes")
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
        with c.loop(6, n // 32):
            _partial(c, 10 + i)
            c.store(4, 19)
            c.add(19, 4)
        c.li(7, n * 4)
        c.r("add", out, out, 7)
    return parallel(c, "qwen35_te_reduce_join", rendezvous=rendezvous)
