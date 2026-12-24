"""FP16 dot pairs on the four XH2 vector processors of each tile."""

from inference.xh2_te import _barrier
from inference.xh2_te_codegen import _issue, _jump, WORKSPACE_OFFSET
from inference.xh2_vector import _branch

BLOCK = 16
ROW = 256  # Keep each key aligned. The 288-byte delta/decay rows follow all keys.
HEAD_ROW_BYTES = 544
# On-chip addresses use 16-byte blocks. Each dot returns a padded FP32.
KEYS, CURRENT, SCORES = 0xC000, 0x10000, 0x16000
SHAPE = 0x4000000003000000


def _issue_regs(c, key, *regs):
    for i in range(len(regs) // 2):
        a, b = regs[2 * i : 2 * i + 2]
        f = key + len(regs) // 2 - 1 - i
        c.word(f << 25 | b << 20 | a << 15 | 3 << 12 | 0x7B, "custom")


def _shl(c, d, s, n):
    c.word(n << 20 | s << 15 | 1 << 12 | d << 7 | 19, "slli")


def _skip(c, pos, reg):
    c.words[pos] = _branch(reg, 0, 4 * (len(c.words) - pos)) & ~(1 << 12)


def _begin_dma(c):
    """Return the constant loader and the per-tile transfer emitters."""
    # One producer per tile, with the chip and tile mask derived from hart ID.
    # x3,x4,x5 hold the source, query and destination in 64-byte GM units.
    pool = {}

    def const(r, v):
        if v < 2048:
            c.li(r, v)
        else:
            offset = pool.setdefault(v, 8 * len(pool))
            c.i("ld", r, 31, offset)

    anchor = len(c.words)
    c.words.extend([0, 0])
    c.i("csrrs", 20, 0, 0xCF2)
    c.i("srli", 21, 20, 4)
    c.i("andi", 21, 21, 1)
    c.i("srli", 20, 20, 2)
    c.i("andi", 20, 20, 3)
    _shl(c, 22, 20, 1)
    c.r("add", 22, 22, 21)
    c.li(23, 1 << 16)
    c.word(22 << 20 | 23 << 15 | 1 << 12 | 23 << 7 | 51, "sll")
    _shl(c, 20, 20, 52)
    c.r("add", 20, 20, 23)
    const(23, 0x3F0000100)
    c.r("add", 30, 20, 23)  # _issue uses x20 for wait events.

    def shape(size, shift):
        if size is not None:
            const(21, (size - 1) << 36)
            const(23, SHAPE + size // 16 - 1)
        else:
            _shl(c, 21, 7, shift)
            c.add(21, -1)
            c.i("srli", 22, 21, 4)
            const(23, SHAPE)
            c.r("add", 23, 23, 22)
            _shl(c, 21, 21, 36)

    def load(ptr, addr, size, event):
        shape(size, 11)
        const(22, addr << 14)
        const(24, (addr << 38) + 0x400 + event)
        _issue_regs(c, 4, 21, 22, 23, ptr, 30, 24)
        c.words.extend(_issue([(60, event)], {}))

    def finish():
        _finish_dma(c, anchor, pool)

    return const, shape, load, finish


def _finish_dma(c, anchor, pool):
    # x31 points to a small read-only literal pool skipped by every hart.
    start = (len(c.words) + 2) & ~1
    delta = 4 * (start - anchor)
    hi = (delta + 2048) & ~4095
    c.words[anchor] = hi | 31 << 7 | 0x17
    c.words[anchor + 1] = ((delta - hi) & 4095) << 20 | 31 << 15 | 31 << 7 | 19
    c.words.append(_jump(4 * (start + 2 * len(pool) - len(c.words))))
    if len(c.words) < start:
        c.words.append(0x13)
    for v in pool:
        c.words.extend([v & 0xFFFFFFFF, v >> 32])


def _commands(c, *, channels=None, reuse=False):
    # Variable passes use x7 groups of eight rows, up to 256 rows.
    # A GQA pair shares a single key/value bank over both x27 iterations.
    if channels not in (None, 64, 128):
        raise ValueError("Expected a history pass or full channel bank")
    const, shape, load, finish = _begin_dma(c)
    load(4, CURRENT, 512, 0xD2)
    const(29, SHAPE + 15)
    # Save both query descriptors in x8..x11. Lane 0 needs neither the
    # original Q/K pointers nor the pack loop's temporaries after the barrier.
    for j in range(2):
        b = CURRENT + 16 * j
        const(8 + j, b << 14)
        const(10 + j, 0x2FE000000015 + (b << 19))
    if reuse:
        c.li(21, 2)
        skip = len(c.words)
        c.words.append(0)
    load(3, KEYS, ROW * channels if channels else None, 0xD3)
    if reuse:
        c.words[skip] = _branch(27, 21, 4 * (len(c.words) - skip))
    # Per key, advance 16 on-chip blocks for K and two 4-block scores.
    # The low event field in x23/x24 advances by two and wraps at 16.
    const(25, (8 << 46) + (16 << 14))
    const(26, (8 << 38) + (16 << 12) + 2)
    for j in range(2):
        y = SCORES + 4 * j
        const(21 + j, (y << 46) + (KEYS << 14))
        const(23 + j, 0x5500001140000240 + (KEYS << 12) + (y << 38) + j)
    # Each batch uses all 16 event IDs, then reuses them only after
    # the corresponding waits. x2 is free in the inline VP kernels.
    if channels:
        c.li(2, channels // 8)
    else:
        c.add(2, 0, 7)
    with c.countdown(2):
        for i in range(8):
            for j in range(2):
                lane = (2 * i + j) % 4
                _issue_regs(
                    c, 72 + 16 * lane, 0, 0, 8 + j, 21 + j, 29, 29, 10 + j, 23 + j
                )
                c.r("add", 21 + j, 21 + j, 25)
                c.r("add", 23 + j, 23 + j, 26)
        c.words.extend(_issue([(60, e) for e in range(0x40, 0x50)], {}))
        for j in range(2):
            c.add(23 + j, -16)
    shape(channels * 128 if channels else None, 10)
    const(22, SCORES << 14)
    const(24, 0x1F80)
    const(25, 0x5400008E5 + (SCORES << 12))
    _issue_regs(c, 0, 21, 22, 23, 5, 24, 25)
    c.words.extend(_issue([(60, 0xE5)], {}))
    finish()


def workspace(capacity):
    if type(capacity) is not int or not 16 <= capacity <= 256 or capacity % BLOCK:
        raise ValueError("VP history requires a multiple of 16 up to 256")
    return 16 * (capacity * 136 + 512)


def query_pointer(c, *, adjacent=False):
    """Set x3 to this convolution hart's FP16 output in the shared workspace."""
    # Each head stores K then Q, independent of the convolution hart layout.
    c.i("csrrs", 5, 0, 0xCF3)
    c.i("srli", 5, 5, 24)
    c.i("ld", 3, 5, WORKSPACE_OFFSET)
    c.i("csrrs", 28, 0, 0xCF2)
    if adjacent:
        c.i("andi", 28, 28, 31)
        c.i("srli", 29, 28, 1)
    else:
        c.i("andi", 29, 28, 15)
    c.li(30, workspace(256) // 16)
    c.r("mul", 29, 29, 30)
    c.r("add", 3, 3, 29)
    c.i("andi", 28, 28, 1 if adjacent else 16)
    _shl(c, 28, 28, 8 if adjacent else 4)
    c.add(3, 256)
    c.r("sub", 3, 3, 28)


def dots(
    c,
    capacity,
    *,
    vp_update=False,
    early_vp=False,
    packed_qk=False,
    local_gate=False,
    local_k=False,
    dot_ready=False,
):
    from .qwen35_history import _pairs, _compress, _current_dot, _wide_update

    # x17 points to the current key, x19 to this hart's delta half.
    # x18 -> [K,Q][128 B per raw pair][8 B per scaled pair] per head.
    c.i("ld", 18, 5, WORKSPACE_OFFSET)
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 31)
    c.i("srli", 29, 28, 1)
    c.li(30, workspace(capacity) // 16)
    c.r("mul", 29, 29, 30)
    c.r("add", 18, 18, 29)
    c.i("andi", 27, 28, 1)
    _shl(c, 27, 27, 7)
    c.r("add", 8, 18, 27)
    c.r("add", 9, 17, 27)
    if packed_qk:
        from .qwen35_kernels import _sd

        # Q and K are already in the VP buffer. Only copy K to persistent
        # history. Odd lanes still use the FP32 inputs for the current dot.
        for k in (0, 8):
            for j in range(8):
                c.i("ld", 21 + j, 8, (j + k) * 8)
            for j in range(8):
                _sd(c, 21 + j, 9, (j + k) * 8)
        c.i("csrrs", 28, 0, 0xCF2)
    else:
        _shl(c, 27, 27, 1)
        c.r("add", 6, 10, 27)
        c.r("add", 21, 11, 27)
        c.add(20, 256, 8)
        with c.loop(7, 16):
            # Pack K once. x23 holds the four halves that were just written
            # to the persistent key cache. Copy them directly to the VP query.
            _pairs(c, 21, 8, 23)
            _pairs(c, 6, 12, 25)
            _compress(c, 9, 8)
            c.word(23 << 20 | 8 << 15 | 3 << 12 | 35, "sd")
            _compress(c, 20, 12)
            c.add(8, 8)
            c.add(21, 16)
            c.add(6, 16)
    c.words.extend(_issue(_barrier(), {}))
    if not dot_ready:
        # Lanes 1 and 3 compute current Q.K while lane 0 issues both VP streams.
        # Valid positions use at most capacity-1 scaled pairs. The last 8 bytes
        # are private to this head and never written by the scaling loop.
        c.i("andi", 27, 28, 1)
        skip = len(c.words)
        c.words.append(0)
        if local_k:
            from .qwen35_te import STACK_TOP

            c.li(11, STACK_TOP - 512)
        _current_dot(c)
        c.li(7, workspace(capacity) // 16 - 8)
        c.r("add", 7, 18, 7)
        c.store(30, 7)
        _skip(c, skip, 27)
    _dispatch(c, capacity)
    c.words.extend(_issue(_barrier(), {}))
    c.add(18, 512)
    _shl(c, 7, 15, 7)
    c.r("add", 3, 18, 7)
    c.li(7, 128 * capacity)
    c.r("add", 18, 18, 7)
    c.load(30, 18, 8 * capacity - 8)
    if vp_update:
        from .qwen35_delta import update

        update(c, early=early_vp, local_gate=local_gate)
    else:
        _wide_update(c, True, vp=True)


def scale_dots(c, *, planar=False):
    """Even and odd harts scale K and Q respectively, newest row first."""
    # Planar x19 points directly at the current decay. Otherwise x19
    # addresses a private 128-byte delta half. Both harts read the
    # same decay at byte 256. Raw K/Q scores are 64 bytes apart, scaled
    # K/Q results are adjacent FP32 words. Preserve f30's saved bits in x8.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    c.li(27, 128)
    c.r("mul", 27, 28, 27)
    if planar:
        c.add(20, 0, 19)
    else:
        c.r("sub", 20, 19, 27)
    c.i("srli", 27, 27, 1)
    c.r("add", 3, 3, 27)
    c.i("srli", 27, 27, 4)
    c.r("add", 9, 18, 27)
    c.add(21, 0, 15)
    skip = len(c.words)
    c.words.append(0)
    c.load(26, 13)
    with c.countdown(21):
        c.add(20, -4 if planar else -288)
        c.add(3, -128)
        c.load(23, 20, 0 if planar else 256)
        c.load(24, 3)
        c.fp("mul", 24, 24, 26)
        c.fp("mul", 26, 26, 23)
        c.store(24, 9)
        c.add(9, 8)
    _skip(c, skip, 21)
    c.words.extend(_issue(_barrier(), {}))


def _dispatch(c, capacity):
    # _current_dot uses x28 for a K load. Re-read the executing lane.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 3)
    skip = len(c.words)
    c.words.extend([0, 0])
    # Lane 0 runs both heads, so consecutive heads never alias on-chip data.
    c.li(6, ROW)
    c.r("mul", 6, 15, 6)
    c.r("sub", 3, 17, 6)
    c.i("srli", 3, 3, 6)
    c.i("srli", 4, 18, 6)
    with c.loop(6, 2):
        c.add(5, 8, 4)
        c.add(7, 7, 15)
        c.i("srli", 7, 7, 3)
        c.add(1, 0, 3)
        _commands(c)
        c.li(7, capacity * HEAD_ROW_BYTES // 64)
        c.r("add", 3, 1, 7)
        c.add(4, workspace(capacity) // 1024)
    c.words[skip] = _branch(28, 0, 4 * (len(c.words) - skip))
    _skip(c, skip + 1, 15)
