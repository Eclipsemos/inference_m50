"""Short-context Gated DeltaNet via the exact rank-one expansion in real arithmetic.

Each stored row holds K, beta * (V - prediction), decay and seven pad
floats. Walk rows backwards, multiplying intervening decays (including
the current one). No division, truncation or host-side state update.
The changed FP32 reduction order makes this path opt-in. Optional FP16
storage rounds K and delta only on write, preserving FP32 decay and math.
Each compact row contains 256 halfwords and 32 bytes for decay and padding.
VP history stores the same data as two contiguous planes per head so that
all keys start at a 64-byte aligned address. The optional second VP pass
uses the transposed layout described in qwen35_delta.
"""

from dataclasses import replace
from .graph import plan
from .qwen35_kernels import recurrent
from .qwen35_kernels import Kernel, tensor, parallel, partition
from inference.xh2_vector import _branch


def _expand(c, r, f):
    """Expand a little-endian group of four FP16 values into FP32."""
    for i in range(4):
        c.word(122 << 25 | r << 15 | (f + i) << 7 | 83, "fp_raw")
        if i < 3:
            c.i("srli", r, r, 16)
    for i in range(4):
        c.word(
            32 << 25 | 2 << 20 | (f + i) << 15 | 7 << 12 | (f + i) << 7 | 83, "fp_raw"
        )


def _compress(c, ptr, f, *, temp=0):
    """Round four values for storage. Keep the original FP32 registers live."""
    # History can reuse f0..3. Normalization needs its scale in f1.
    for i in range(4):
        c.word(34 << 25 | (f + i) << 15 | 7 << 12 | (temp + i) << 7 | 83, "fp_raw")
    for i in range(4):
        c.word(114 << 25 | (temp + i) << 15 | (23 + i) << 7 | 83, "fp_raw")
    for r in range(23, 27):
        c.word(48 << 20 | r << 15 | 1 << 12 | r << 7 | 19, "slli")
    for i in range(3):
        c.i("srli", 23 + i, 23 + i, 48 - 16 * i)
    c.r("add", 23, 23, 24)
    c.r("add", 25, 25, 26)
    c.r("add", 23, 23, 25)
    c.word(23 << 20 | ptr << 15 | 3 << 12 | 35, "sd")
    c.add(ptr, 8)


def _pairs(c, base, f, x):
    for j in range(2):
        c.i("ld", x + j, base, j * 8)
    for j in range(2):
        c.fp("bits", f + 2 * j, x + j)
        c.i("srli", x + j, x + j, 32)
        c.fp("bits", f + 2 * j + 1, x + j)


def _sum4(c, a):
    c.fp("add", a, a, a + 1)
    c.fp("add", a + 2, a + 2, a + 3)
    c.fp("add", a, a, a + 2)


def _two_rows(c):
    """Process the two newest remaining rows without spilling partial sums."""
    c.add(20, -1056)
    c.add(22, -1056)
    # Free f0..3 for products. x9 holds the running decay. Restore the
    # other three constants after the loop over pairs.
    c.word(112 << 25 | 1 << 15 | 9 << 7 | 83, "fp_raw")
    _dots(c)
    c.fp("bits", 1, 9)
    for k in (4, 12):
        if k == 12:
            c.add(20, -1056)
        for a in (k, k + 4):
            _sum4(c, a)
            c.fp("mul", a, a, 1)
        c.load(5, 20, 1024)
        c.fp("mul", 1, 1, 5)
    _accumulate(c)


def _dots(c):
    c.add(23, 0, 20)
    c.add(24, 0, 11)
    c.add(25, 0, 10)
    c.add(8, -1056, 20)
    for j in range(4, 20):
        c.fp("bits", j, 0)
    with c.loop(7, 32):
        _pairs(c, 23, 20, 26)
        _pairs(c, 8, 24, 28)
        for j in range(2):
            _pairs(c, 24 + j, 28, 30)
            for i in range(4):
                c.fp("mul", i, 20 + i, 28 + i)
            for i in range(4):
                c.fp("mul", 28 + i, 24 + i, 28 + i)
            for a, b in ((4 + 4 * j, 0), (12 + 4 * j, 28)):
                for i in range(4):
                    c.fp("add", a + i, a + i, b + i)
        for ptr in (23, 8, 24, 25):
            c.add(ptr, 16)


def _accumulate(c):
    # f4/f8 and f12/f16 hold the coefficients for the two rows. Each
    # output is read once and updated twice, newest first.
    c.add(23, 0, 19)
    c.add(24, 0, 16)
    c.add(25, 0, 22)
    c.add(22, -1056)
    c.add(8, 0, 22)
    with c.loop(7, 16):
        _pairs(c, 23, 20, 26)
        _pairs(c, 24, 24, 28)
        for ptr, coeff in ((25, 4), (8, 12)):
            _pairs(c, ptr, 28, 30)
            for i in range(4):
                c.fp("mul", (5, 6, 7, 9)[i], 28 + i, coeff)
                c.fp("mul", 28 + i, 28 + i, coeff + 4)
            for i in range(4):
                c.fp("add", 20 + i, 20 + i, (5, 6, 7, 9)[i])
                c.fp("add", 24 + i, 24 + i, 28 + i)
        for i in range(4):
            c.store(20 + i, 23, 4 * i)
            c.store(24 + i, 24, 4 * i)
        for ptr in (23, 24, 25, 8):
            c.add(ptr, 16)


def _paired_prefix(c):
    c.i("srli", 21, 15, 1)
    skip = len(c.words)
    c.words.append(0)
    with c.countdown(21):
        _two_rows(c)
    c.const(0, 0)
    c.load(2, 14)
    c.const(3, 128**-0.5)
    c.words[skip] = _branch(21, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)
    c.i("andi", 21, 15, 1)


def _one_dot(c, half=False):
    c.add(23, 0, 20)
    c.add(24, 0, 11)
    c.add(25, 0, 10)
    # Compute the two coefficients (K_old dot K, K_old dot Q).
    for j in range(8):
        c.fp("add", 4 + j, 0, 0)
    with c.loop(7, 32):
        if half:
            c.i("ld", 26, 23, 0)
            _expand(c, 26, 12)
        for j in range(int(half), 3):
            _pairs(c, 23 + j, 12 + 4 * j, 26 + 2 * j)
        for j in range(4):
            c.fp("mul", 16 + j, 12 + j, 16 + j)
            c.fp("mul", 20 + j, 12 + j, 20 + j)
        for j in range(8):
            c.fp("add", 4 + j, 4 + j, 16 + j)
        for ptr in (23, 24, 25):
            c.add(ptr, 8 if half and ptr == 23 else 16)


def _column_row(c, off, decay):
    # Move back one row and undo two increments of 16 bytes. The decay
    # register is reused as scratch after updating the running product.
    c.add(22, -1088)
    c.add(20, -1056)
    c.i("ld", 27, 20, 1024)
    c.fp("bits", decay, 27)
    c.i("ld", 26, 9, off)
    c.fp("bits", 24, 26)
    c.i("srli", 26, 26, 32)
    c.fp("bits", 25, 26)
    c.fp("mul", 24, 24, 26)
    c.fp("mul", 25, 25, 26)
    c.fp("mul", 26, 26, decay)
    for j in range(2):
        _pairs(c, 22, 16, 26)
        c.add(22, 16)
        for a in range(4):
            c.fp("mul", 20 + a, 16 + a, 24)
            c.fp("mul", 16 + a, 16 + a, 25)
        for a in range(4):
            col = 4 * j + a
            c.fp("add", col, col, 20 + a)
            c.fp("add", 8 + col, 8 + col, 16 + a)


def _unpack(c, reg, f):
    for k in range(2):
        c.fp("bits", f + 2 * k, reg + k)
        c.i("srli", reg + k, reg + k, 32)
        c.fp("bits", f + 2 * k + 1, reg + k)


def _dot_batch(c, pairs, half=False):
    """Share one K and Q stripe across 2, 4 or 8 history rows.

    Sibling harts own alternating pairs. x20 addresses the newest assigned
    row, x9 the corresponding coefficient slot. x5 is free after loading the
    workspace. Keep sixteen FP32 accumulators live, splitting each dot into
    fewer partial sums for larger batches.
    """
    stride = 544 if half else 1056
    partials = 4 // pairs
    ptrs = (23, 8, 6, 3)[:pairs]
    c.add(23, 0, 20)
    c.add(24, 0, 11)
    c.add(25, 0, 10)
    c.li(29, 4 * stride)
    for prev, ptr in zip(ptrs, ptrs[1:]):
        c.r("sub", ptr, prev, 29)
    for j in range(16):
        c.fp("bits", j, 0)

    def load_pair(index):
        # Alternate groups of four integer registers to prefetch the next pair.
        base = 26 if index % 2 else 30
        for r in range(2):
            reg = base if not r else (28 if index % 2 else 4)
            for k in range(1 if half else 2):
                c.i("ld", reg + k, ptrs[index], 8 * k - r * stride)

    with c.loop(7, 32):
        for reg, ptr in ((26, 24), (28, 25)):
            for i in range(2):
                c.i("ld", reg + i, ptr, i * 8)
        load_pair(0)
        _unpack(c, 26, 16)
        _unpack(c, 28, 20)
        for j in range(pairs):
            if j + 1 < pairs:
                load_pair(j + 1)
            for t, r in enumerate((26, 28) if j % 2 else (30, 4)):
                (_expand if half else _unpack)(c, r, 24)
                for i in range(4):
                    for a in range(2):
                        dst = (4 * j + 2 * t + a) * partials + i % partials
                        c.fma(dst, 24 + i, 16 + 4 * a + i)
        for ptr in (*ptrs, 24, 25):
            c.add(ptr, 8 if half and ptr in ptrs else 16)

    for j in range(4 * pairs):
        acc = j * partials
        if partials == 4:
            _sum4(c, acc)
        elif partials == 2:
            c.fp("add", acc, acc, acc + 1)
        c.store(acc, 9, (j // 4) * 32 + j % 4 * 4)
    c.add(9, 32 * pairs)
    c.li(29, 4 * stride * pairs)
    c.r("sub", 20, 20, 29)


def _batch_prefix(c, half=False):
    # x21 counts pairs for this hart. The shorter tails never access a spare row.
    for shift in (2, 1, 0):
        c.i("srli", 22, 21, shift)
        c.i("andi", 21, 21, (1 << shift) - 1)
        skip = len(c.words)
        c.words.append(0)
        with c.countdown(22):
            _dot_batch(c, 1 << shift, half)
        c.words[skip] = _branch(22, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)


def _fma_row(c):
    # Read the eight delta values while the two shared coefficients arrive.
    c.add(22, -1056)
    c.add(20, -1056)
    c.i("ld", 27, 20, 1024)
    c.i("ld", 26, 9, 0)
    for j in range(4):
        c.i("ld", 28 + j, 22, 8 * j)
    c.fp("bits", 23, 27)
    c.fp("bits", 24, 26)
    c.i("srli", 26, 26, 32)
    c.fp("bits", 25, 26)
    c.fp("mul", 24, 24, 26)
    c.fp("mul", 25, 25, 26)
    c.fp("mul", 26, 26, 23)
    for j in range(2):
        _unpack(c, 28 + 2 * j, 16)
        for a in range(4):
            col = 4 * j + a
            c.fma(col, 16 + a, 24)
            c.fma(8 + col, 16 + a, 25)


def _scale_dots(c, half=False):
    """The even hart scales the shared dot pairs once, newest first."""
    stride = 544 if half else 1056
    from inference.xh2_te_codegen import _issue
    from inference.xh2_te import _barrier

    c.add(20, 0, 17)
    c.add(9, 0, 18)
    c.add(21, 0, 15)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    skip = len(c.words)
    c.words.extend([0, 0])
    c.load(26, 13)
    with c.countdown(21):
        c.add(20, -stride)
        c.i("ld", 27, 20, 512 if half else 1024)
        c.i("ld", 26, 9, 0)
        c.fp("bits", 23, 27)
        c.fp("bits", 24, 26)
        c.i("srli", 26, 26, 32)
        c.fp("bits", 25, 26)
        c.fp("mul", 24, 24, 26)
        c.fp("mul", 25, 25, 26)
        c.fp("mul", 26, 26, 23)
        c.store(24, 9, 0)
        c.store(25, 9, 4)
        c.add(9, 8)
    c.words[skip] = _branch(28, 0, 4 * (len(c.words) - skip))
    c.words[skip + 1] = _branch(21, 0, 4 * (len(c.words) - skip - 1)) & ~(1 << 12)
    c.words.extend(_issue(_barrier(), {}))


def _wide_update(c, half=False, vp=False, mirrored=False, local_gate=False):
    stride = 256 if mirrored else 288 if vp else 544 if half else 1056
    from .qwen35_wide import out4

    if local_gate:
        from .qwen35_te import PACK_SCRATCH

        c.li(11, PACK_SCRATCH)

    c.word(112 << 25 | 30 << 15 | 8 << 7 | 83, "fp_raw")
    if vp:
        from .qwen35_vp import scale_dots

        scale_dots(c, planar=mirrored)
        if mirrored:
            from .qwen35_delta import mirror_pointers, mirror_store

            mirror_pointers(c)
    else:
        _scale_dots(c, half)
    # Keep the Q.K bits in x8 across the stripes. Each 12-column pass
    # leaves f24..27 for deltas and f28..29 for the scaled coefficients.
    for n, count in [(12, 4), (8, 2)]:
        with c.loop(6, count):
            for j in range(2 * n):
                c.fp("bits", j, 0)
            c.add(22, 0, 19)
            c.add(9, 0, 18)
            c.add(21, 0, 15)
            skip = len(c.words)
            c.words.append(0)
            with c.countdown(21):
                c.add(22, -stride)
                c.i("ld", 26, 9, 0)
                group = 4 if half else 2
                regs = (23, 24, 25, 29, 30, 31)[: n // group]
                for j, r in enumerate(regs):
                    c.i("ld", r, 22, 8 * j)
                c.fp("bits", 28, 26)
                c.i("srli", 26, 26, 32)
                c.fp("bits", 29, 26)
                for j, r in enumerate(regs):
                    if half:
                        f = 24
                        _expand(c, r, f)
                    else:
                        f = 24 + 2 * (j % 2)
                        c.fp("bits", f, r)
                        c.i("srli", r, r, 32)
                        c.fp("bits", f + 1, r)
                    for i in range(group):
                        c.fma(group * j + i, f + i, 28)
                        c.fma(n + group * j + i, f + i, 29)
                c.add(9, 8)
            c.words[skip] = _branch(21, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)
            c.load(31, 14)
            c.fp("bits", 30, 8)
            c.const(29, 128**-0.5)
            for i in range(0, n, 4):
                _pairs(c, 12, 24, 26)
                c.add(12, 16)
                for j in range(4):
                    c.fp("sub", 24 + j, 24 + j, i + j)
                for j in range(4):
                    c.fp("mul", 24 + j, 24 + j, 31)
                if half:
                    _compress(c, 19, 24)
                    if mirrored:
                        mirror_store(c)
                else:
                    out4(c, 19, (24, 25, 26, 27))
                for j in range(4):
                    c.fp("mul", 24 + j, 24 + j, 30)
                for j in range(4):
                    c.fp("add", 24 + j, n + i + j, 24 + j)
                for j in range(4):
                    c.fp("mul", 24 + j, 24 + j, 29)
                out4(c, 16, (24, 25, 26, 27), mirror=11 if local_gate else None)


def _current_dot(c):
    """Accumulate Q.K in f30 in the original FP32 order. Clobbers x26..29."""
    c.const(30, 0)
    with c.loop(7, 32):
        _pairs(c, 10, 8, 26)
        _pairs(c, 11, 12, 28)
        for j in range(4):
            c.fp("mul", 8 + j, 8 + j, 12 + j)
        for j in range(4):
            c.fp("add", 30, 30, 8 + j)
        c.add(10, 16)
        c.add(11, 16)


def _update_columns(c, batched, wide=False, half=False):
    """Fuse the rank-one update into the loop over stripes of eight columns."""
    from .qwen35_wide import out4

    _current_dot(c)
    if wide:
        _wide_update(c, half)
        return
    c.load(29, 13)
    c.const(28, 1)
    c.load(31, 14)
    c.const(27, 128**-0.5)
    with c.loop(6, 8):
        for j in range(16):
            c.fp("bits", j, 0)
        c.fp("mul", 26, 29, 28)
        c.add(20, 0, 17)
        c.add(22, 0 if batched else 32, 19)
        c.add(9, 0, 18)
        c.add(21, 0, 15)
        skip = len(c.words)
        c.words.append(0)
        with c.countdown(21):
            if batched:
                _fma_row(c)
            else:
                _column_row(c, 0, 23)
            c.add(9, 8)
        c.words[skip] = _branch(21, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)
        for i in (0, 4):
            _pairs(c, 12, 16, 26)
            c.add(12, 16)
            for j in range(4):
                c.fp("sub", 16 + j, 16 + j, i + j)
            for j in range(4):
                c.fp("mul", 16 + j, 16 + j, 31)
            out4(c, 19, (16, 17, 18, 19))
            for j in range(4):
                c.fp("mul", 16 + j, 16 + j, 30)
            for j in range(4):
                c.fp("add", 16 + j, 8 + i + j, 16 + j)
            for j in range(4):
                c.fp("mul", 16 + j, 16 + j, 27)
            out4(c, 16, (16, 17, 18, 19))


def _columns(c):
    """Keep both predictions in registers across all pairs for eight columns."""
    c.add(23, 0, 19)
    c.add(24, 0, 16)
    c.const(28, 1)
    c.fp("mul", 29, 1, 28)
    with c.loop(6, 8):
        for j in range(16):
            c.fp("bits", j, 0)
        c.fp("mul", 26, 29, 28)
        c.add(20, 0, 17)
        c.add(22, 32, 23)
        c.add(9, 0, 18)
        c.i("srli", 21, 15, 1)
        with c.countdown(21):
            for i in range(2):
                _column_row(c, 8 * i, 27)
            c.add(9, 16)
        for j in range(8):
            c.store(j, 23, 4 * j)
            c.store(8 + j, 24, 4 * j)
        c.add(23, 32)
        c.add(24, 32)
    # Restore the last processed row for the optional single-row tail.
    c.add(22, -256)
    c.fp("mul", 1, 26, 28)


def _last_dot(c, half=False):
    stride = 544 if half else 1056
    # The last unpaired row is shared as well. Only one hart writes it.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    c.i("andi", 29, 15, 1)
    solo = len(c.words)
    c.words.append(0)
    c.words.append(0)
    c.li(29, stride)
    c.r("mul", 29, 15, 29)
    c.r("sub", 20, 17, 29)
    c.add(9, -1, 15)
    c.li(29, 8)
    c.r("mul", 9, 9, 29)
    c.r("add", 9, 9, 18)
    c.const(0, 0)
    _one_dot(c, half)
    for a in (4, 8):
        _sum4(c, a)
        c.store(a, 9, a - 4)
    c.words[solo] = _branch(28, 0, 4 * (len(c.words) - solo))
    c.words[solo + 1] = _branch(29, 0, 4 * (len(c.words) - solo - 1)) & ~(1 << 12)


def _shared_prefix(c, capacity, columns, fused, batched=False, wide=False, half=False):
    """Each hart computes alternating pairs of inner products for its head."""
    stride = 544 if half else 1056
    from inference.xh2_te_codegen import WORKSPACE_OFFSET

    # x18 starts at the newest pair. Each record contains K.K and Q.K
    # for two rows. x13 points at the original decay, x14 at beta.
    c.i("ld", 18, 5, WORKSPACE_OFFSET)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("andi", 27, 28, 1)
    c.i("srli", 28, 28, 1)
    c.li(29, capacity * 8)
    c.r("mul", 29, 29, 28)
    c.r("add", 18, 18, 29)
    c.li(29, 16)
    c.r("mul", 9, 27, 29)
    c.r("add", 9, 9, 18)
    c.li(29, 2 * stride)
    c.r("mul", 29, 27, 29)
    c.r("sub", 20, 17, 29)
    c.add(20, -stride)
    c.i("srli", 21, 15, 1)
    c.add(21, 1)
    c.r("sub", 21, 21, 27)
    c.i("srli", 21, 21, 1)
    if batched:
        _batch_prefix(c, half)
    else:
        _pair_prefix(c)
    _finish_prefix(c, columns, fused, batched, wide, half)


def _pair_prefix(c):
    skip = len(c.words)
    c.words.append(0)
    with c.countdown(21):
        _dots(c)
        for j in range(4):
            _sum4(c, 4 + 4 * j)
            c.store(4 + 4 * j, 9, 4 * j)
        c.add(9, 32)
        c.li(29, 4224)
        c.r("sub", 20, 20, 29)
    c.words[skip] = _branch(21, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)


def _finish_prefix(c, columns, fused, batched, wide, half=False):
    from inference.xh2_te import _barrier
    from inference.xh2_te_codegen import _issue

    # Both harts of each head share a tile. Finish all writes, including
    # the final unpaired producer, before either hart consumes its record.
    if fused:
        _last_dot(c, half)
    # Only siblings in this tile exchange data. Keep the full inter-tile
    # completion sequence for the kernel exit, once per invocation.
    c.words.extend(_issue(_barrier(), {}))
    if fused:
        _update_columns(c, batched, wide, half)
        return
    c.load(1, 13)
    c.add(20, 0, 17)
    c.i("srli", 21, 15, 1)
    skip = len(c.words)
    c.words.append(0)
    if columns:
        _columns(c)
    else:
        with c.countdown(21):
            for j in range(4):
                c.load(4 + j * 4, 18, j * 4)
            c.add(18, 16)
            for k in (4, 12):
                c.add(20, -1056)
                c.load(5, 20, 1024)
                for a in (k, k + 4):
                    c.fp("mul", a, a, 1)
                c.fp("mul", 1, 1, 5)
            c.add(22, -1056)
            _accumulate(c)
    c.words[skip] = _branch(21, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)
    c.const(0, 0)
    c.load(2, 14)
    c.const(3, 128**-0.5)
    c.i("andi", 21, 15, 1)


def history(
    capacity,
    *,
    paired=True,
    shared=False,
    columns=False,
    fused=False,
    batched=False,
    wide=False,
    half=False,
    vp=False,
    vp_update=False,
    early_vp=False,
    packed_qk=False,
    local_v=False,
    local_k=False,
    local_gate=False,
    dot_ready=False,
):
    if dot_ready and not local_k:
        raise ValueError("Early dot requires private K")
    if local_k and not local_v:
        raise ValueError("Private keys require private values")
    if local_gate and not local_v:
        raise ValueError("Local gate requires local V")
    if local_v and not packed_qk:
        raise ValueError("Local V requires packed Q/K")
    if packed_qk and not vp_update:
        raise ValueError("Packed queries require VP update")
    stride = 544 if half else 1056
    if vp_update and (not vp or capacity != 256):
        raise ValueError("VP update requires 256 rows of VP history")
    if vp and not half:
        raise ValueError("VP dots require FP16 history")
    if half and not wide:
        raise ValueError("FP16 storage requires wide history")
    if wide and not batched:
        raise ValueError("Wide update requires batched history")
    if type(capacity) is not int or not 1 <= capacity <= 256:
        raise ValueError("Expected 1..256 history rows")
    if shared and not paired:
        raise ValueError("Shared dots require paired history")
    if batched and not fused:
        raise ValueError("Batched dots require fused history")
    if fused and not columns:
        raise ValueError("Fused update requires column accumulation")
    if columns and not shared:
        raise ValueError("Column accumulation requires shared dots")
    shape = (16, 128)
    c = Kernel(
        [
            tensor("q", shape),
            tensor("k", shape),
            tensor("v", shape),
            tensor("decay", (16,)),
            tensor("beta", (1, 16)),
            tensor("position", (1,), "int32"),
        ],
        [
            tensor("y", shape),
            tensor("delta_state", (16, capacity, 272), "int16")
            if half
            else tensor("delta_state", (16, capacity, 264)),
        ],
    )
    # Two harts per head, each responsible for 64 output values.
    if local_v:
        from .qwen35_te import VALUE_SCRATCH

        c.li(12, VALUE_SCRATCH)
    else:
        partition(c, 12, 256)
    partition(c, 16, 256)
    c.i("lw", 15, 15, 0)
    c.li(6, capacity)
    if shared:
        c.words.append((_branch(15, 6, 8) & ~(7 << 12)) | (6 << 12))  # bltu
    guard = len(c.words)
    c.words.append(0)
    c.i("andi", 27, 28, 1)
    c.i("srli", 28, 28, 1)
    for ptr, width in [(10, 512), (11, 512), (13, 4), (14, 4), (17, capacity * stride)]:
        c.li(29, width)
        c.r("mul", 29, 29, 28)
        c.r("add", ptr, ptr, 29)
    c.li(29, 256)
    c.r("mul", 27, 27, 29)
    c.li(6, 256 if vp else stride)
    c.r("mul", 6, 15, 6)
    c.r("add", 17, 17, 6)
    c.load(1, 13)
    c.load(2, 14)
    c.const(3, 128**-0.5)
    c.const(0, 0)
    # Write K and d; only hart 0 in each pair writes the decay.
    if vp_update:
        from .qwen35_delta import decay

        decay(c)
    elif vp:
        # x17 is K[pos]. x9 is delta[pos] in the separate 288-byte plane.
        c.li(9, capacity * 256)
        c.r("add", 9, 9, 17)
        c.li(6, 32)
        c.r("mul", 6, 15, 6)
        c.r("add", 9, 9, 6)
    c.words.append(_branch(27, 0, 8))
    if vp:
        c.store(1, 9, 0 if vp_update else 256)
    else:
        c.store(1, 17, 512 if half else 1024)
    c.r("add", 18, 11, 27)
    if half:
        c.i("srli", 27, 27, 1)
    c.r("add", 19, 17, 27)
    if half:
        if not vp:
            with c.loop(7, 16):
                _pairs(c, 18, 8, 23)
                _compress(c, 19, 8)
                c.add(18, 16)
        if vp_update:
            c.add(19, 0, 9)
        elif vp:
            c.r("add", 19, 9, 27)
        else:
            c.add(19, 128)
    else:
        for i in range(32):
            c.i("ld", 20, 18, 8 * i)
            off = 8 * i
            c.word(
                (off >> 5) << 25
                | 20 << 20
                | 19 << 15
                | 3 << 12
                | (off & 31) << 7
                | 0x23,
                "sd",
            )
        c.add(19, 512)
    size = 16 * capacity * 8 if shared else 0
    if vp:
        from .qwen35_vp import dots, workspace

        size = workspace(capacity)
        dots(
            c,
            capacity,
            vp_update=vp_update,
            early_vp=early_vp,
            packed_qk=packed_qk,
            local_k=local_k,
            dot_ready=dot_ready,
            local_gate=local_gate,
        )
    elif fused:
        _shared_prefix(c, capacity, columns, True, batched, wide, half)
    else:
        _unfused(c, capacity, paired, shared, columns)
    offset = 4 * (len(c.words) - guard)
    if shared:
        from inference.xh2_te_codegen import _jump

        c.words[guard] = _jump(offset)
    else:
        c.words[guard] = (_branch(15, 6, offset) & ~(7 << 12)) | (7 << 12)
    return parallel(c, "qwen35_vp_history" if vp else "qwen35_history", workspace=size)


def _unfused(c, capacity, paired, shared, columns):
    # Each hart writes one disjoint half of the new delta. Output used as scratch for weighted Q.
    for i in range(32):
        off = i * 8
        for base in (19, 16):
            c.word(
                (off >> 5) << 25 | base << 15 | 3 << 12 | (off & 31) << 7 | 0x23, "sd"
            )
    c.add(20, 0, 17)
    c.add(22, 0, 19)
    if shared:
        _shared_prefix(c, capacity, columns, False)
    elif paired:
        _paired_prefix(c)
    else:
        c.add(21, 0, 15)
    # x20 and x22 walk K and delta in lockstep. f1 carries the cumulative
    # decay. f2 and f3 retain beta and the query scale until the last loop.
    skip = len(c.words)
    c.words.append(0)
    with c.countdown(21):
        c.add(20, -1056)
        c.add(22, -1056)
        _one_dot(c)
        for a in (4, 8):
            _sum4(c, a)
            c.fp("mul", a, a, 1)
        c.load(5, 20, 1024)
        c.fp("mul", 1, 1, 5)
        # Accumulate delta_old times both coefficients.
        c.add(23, 0, 19)
        c.add(24, 0, 16)
        c.add(25, 0, 22)
        with c.loop(7, 16):
            for j in range(3):
                _pairs(c, 23 + j, 12 + 4 * j, 26 + 2 * j)
            for j in range(4):
                c.fp("mul", 24 + j, 20 + j, 4)
                c.fp("mul", 20 + j, 20 + j, 8)
            for j in range(4):
                c.fp("add", 12 + j, 12 + j, 24 + j)
                c.fp("add", 16 + j, 16 + j, 20 + j)
                c.store(12 + j, 23, 4 * j)
                c.store(16 + j, 24, 4 * j)
            for ptr in (23, 24, 25):
                c.add(ptr, 16)
    c.words[skip] = _branch(21, 0, 4 * (len(c.words) - skip)) & ~(1 << 12)
    # Add the current rank-one update, then scale the output.
    c.const(4, 0)
    with c.loop(7, 32):
        _pairs(c, 10, 8, 26)
        _pairs(c, 11, 12, 28)
        for j in range(4):
            c.fp("mul", 8 + j, 8 + j, 12 + j)
        for j in range(4):
            c.fp("add", 4, 4, 8 + j)
        c.add(10, 16)
        c.add(11, 16)
    with c.loop(7, 16):
        for j, ptr in enumerate((12, 19, 16)):
            _pairs(c, ptr, 8 + 4 * j, 26 + 2 * j)
        for j in range(4):
            c.fp("sub", 8 + j, 8 + j, 12 + j)
        for j in range(4):
            c.fp("mul", 8 + j, 8 + j, 2)
        for j in range(4):
            c.store(8 + j, 19, 4 * j)
            c.fp("mul", 8 + j, 8 + j, 4)
        for j in range(4):
            c.fp("add", 16 + j, 16 + j, 8 + j)
        for j in range(4):
            c.fp("mul", 16 + j, 16 + j, 3)
            c.store(16 + j, 16, 4 * j)
        for ptr in (12, 16, 19):
            c.add(ptr, 16)


def upgrade(
    programs,
    capacity,
    *,
    paired=True,
    shared=False,
    columns=False,
    fused=False,
    batched=False,
    wide=False,
    half=False,
    vp=False,
    vp_update=False,
    early_vp=False,
):
    p = programs[0]
    old = recurrent(unroll=8, block=4)
    new = history(
        capacity,
        paired=paired,
        shared=shared,
        columns=columns,
        fused=fused,
        batched=batched,
        wide=wide,
        half=half,
        vp=vp,
        vp_update=vp_update,
        early_vp=early_vp,
    )
    if sum(s.data == old for s in p.steps) != 18:
        raise ValueError("History requires all 18 scheduled delta kernels")
    steps = [
        replace(s, data=new, inputs=(*s.inputs, "position")) if s.data == old else s
        for s in p.steps
    ]
    layout = plan(
        steps,
        p.constants,
        p.outputs,
        separate_tiles=p.plan.get("separate_tiles", False),
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "feeds", "allocation")):
        raise ValueError("History changed the graph interface")
    return {0: replace(p, steps=steps, plan=layout)}
