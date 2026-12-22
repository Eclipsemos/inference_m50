"""Short-context Gated DeltaNet via the exact rank-one expansion in real arithmetic.

Each stored row holds K, beta * (V - prediction), decay and seven pad
floats. Walk rows backwards, multiplying intervening decays (including
the current one). No division, truncation or host-side state update.
The changed FP32 reduction order makes this path opt-in.
"""

from dataclasses import replace
from .graph import plan
from .qwen35_kernels import recurrent
from .qwen35_kernels import Kernel, tensor, parallel, partition
from inference.xh2_vector import _branch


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


def _one_dot(c):
    c.add(23, 0, 20)
    c.add(24, 0, 11)
    c.add(25, 0, 10)
    # Compute the two coefficients (K_old dot K, K_old dot Q).
    for j in range(8):
        c.fp("add", 4 + j, 0, 0)
    with c.loop(7, 32):
        for j in range(3):
            _pairs(c, 23 + j, 12 + 4 * j, 26 + 2 * j)
        for j in range(4):
            c.fp("mul", 16 + j, 12 + j, 16 + j)
            c.fp("mul", 20 + j, 12 + j, 20 + j)
        for j in range(8):
            c.fp("add", 4 + j, 4 + j, 16 + j)
        for ptr in (23, 24, 25):
            c.add(ptr, 16)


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


def _update_columns(c):
    """Fuse the rank-one update into the loop over stripes of eight columns."""
    from .qwen35_wide import out4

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
    c.load(29, 13)
    c.const(28, 1)
    c.load(31, 14)
    c.const(27, 128**-0.5)
    with c.loop(6, 8):
        for j in range(16):
            c.fp("bits", j, 0)
        c.fp("mul", 26, 29, 28)
        c.add(20, 0, 17)
        c.add(22, 32, 19)
        c.add(9, 0, 18)
        c.add(21, 0, 15)
        skip = len(c.words)
        c.words.append(0)
        with c.countdown(21):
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


def _last_dot(c):
    # The last unpaired row is shared as well. Only one hart writes it.
    c.i("csrrs", 28, 0, 0xCF2)
    c.i("andi", 28, 28, 1)
    c.i("andi", 29, 15, 1)
    solo = len(c.words)
    c.words.append(0)
    c.words.append(0)
    c.li(29, 1056)
    c.r("mul", 29, 15, 29)
    c.r("sub", 20, 17, 29)
    c.add(9, -1, 15)
    c.li(29, 8)
    c.r("mul", 9, 9, 29)
    c.r("add", 9, 9, 18)
    c.const(0, 0)
    _one_dot(c)
    for a in (4, 8):
        _sum4(c, a)
        c.store(a, 9, a - 4)
    c.words[solo] = _branch(28, 0, 4 * (len(c.words) - solo))
    c.words[solo + 1] = _branch(29, 0, 4 * (len(c.words) - solo - 1)) & ~(1 << 12)


def _shared_prefix(c, capacity, columns, fused):
    """Each hart computes alternating pairs of inner products for its head."""
    from inference.xh2_te_codegen import WORKSPACE_OFFSET
    from inference.xh2_te import _barrier
    from inference.xh2_te_codegen import _issue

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
    c.li(29, 2112)
    c.r("mul", 29, 27, 29)
    c.r("sub", 20, 17, 29)
    c.add(20, -1056)
    c.i("srli", 21, 15, 1)
    c.add(21, 1)
    c.r("sub", 21, 21, 27)
    c.i("srli", 21, 21, 1)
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
    # Both harts of each head share a tile. Finish all writes, including
    # the final unpaired producer, before either hart consumes its record.
    if fused:
        _last_dot(c)
    # Only siblings in this tile exchange data. Keep the full inter-tile
    # completion sequence for the kernel exit, once per invocation.
    c.words.extend(_issue(_barrier(), {}))
    if fused:
        _update_columns(c)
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


def history(capacity, *, paired=True, shared=False, columns=False, fused=False):
    if type(capacity) is not int or not 1 <= capacity <= 256:
        raise ValueError("Expected 1..256 history rows")
    if shared and not paired:
        raise ValueError("Shared dots require paired history")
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
        [tensor("y", shape), tensor("delta_state", (16, capacity, 264))],
    )
    # Two harts per head, each responsible for 64 output values.
    for ptr in (12, 16):
        partition(c, ptr, 256)
    c.i("lw", 15, 15, 0)
    c.li(6, capacity)
    if shared:
        c.words.append((_branch(15, 6, 8) & ~(7 << 12)) | (6 << 12))  # bltu
    guard = len(c.words)
    c.words.append(0)
    c.i("andi", 27, 28, 1)
    c.i("srli", 28, 28, 1)
    for ptr, width in [(10, 512), (11, 512), (13, 4), (14, 4), (17, capacity * 1056)]:
        c.li(29, width)
        c.r("mul", 29, 29, 28)
        c.r("add", ptr, ptr, 29)
    c.li(29, 256)
    c.r("mul", 27, 27, 29)
    c.li(6, 1056)
    c.r("mul", 6, 15, 6)
    c.r("add", 17, 17, 6)
    c.load(1, 13)
    c.load(2, 14)
    c.const(3, 128**-0.5)
    c.const(0, 0)
    # Write K and d; only hart 0 in each pair writes the decay.
    c.words.append(_branch(27, 0, 8))
    c.store(1, 17, 1024)
    c.r("add", 19, 17, 27)
    c.r("add", 18, 11, 27)
    for i in range(32):
        c.i("ld", 20, 18, 8 * i)
        off = 8 * i
        c.word(
            (off >> 5) << 25 | 20 << 20 | 19 << 15 | 3 << 12 | (off & 31) << 7 | 0x23,
            "sd",
        )
    c.add(19, 512)
    if fused:
        _shared_prefix(c, capacity, columns, True)
    else:
        _unfused(c, capacity, paired, shared, columns)
    offset = 4 * (len(c.words) - guard)
    if shared:
        from inference.xh2_te_codegen import _jump

        c.words[guard] = _jump(offset)
    else:
        c.words[guard] = (_branch(15, 6, offset) & ~(7 << 12)) | (7 << 12)
    return parallel(c, "qwen35_history", workspace=16 * capacity * 8 if shared else 0)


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
    programs, capacity, *, paired=True, shared=False, columns=False, fused=False
):
    p = programs[0]
    old = recurrent(unroll=8, block=4)
    new = history(capacity, paired=paired, shared=shared, columns=columns, fused=fused)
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
