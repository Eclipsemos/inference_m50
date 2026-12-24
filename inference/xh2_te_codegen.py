"""Lower XH2 tensor schedules to position-relative control code."""

from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import groupby
import struct

from .xh2_isa import Instruction, PACKETS, F3, SYSTEM, decode
from .xh2_te import Address, N, LARGE, program
from .xh2_vector import IO_OFFSET, _emit

WORKSPACE_OFFSET = 296
PAGE = 2048
PAGE_REGS = (28, 29, 30, 7, 8, 9, 10, 11, 12, 13, 18, 19)


def _jump(offset, rd=0):
    if offset % 4 or not offset or not -(1 << 20) <= offset < 1 << 20:
        raise ValueError("Dispatch target out of range")
    word = (
        ((offset >> 20 & 1) << 31)
        | ((offset >> 1 & 1023) << 21)
        | ((offset >> 11 & 1) << 20)
        | (offset & 0xFF000)
        | (rd << 7)
        | 0x6F
    )
    if decode(word) != Instruction("jal", rd, imm=offset):
        raise ValueError("Jump round trip failed")
    return word


def _pool(plans):
    # One base register per 2 KiB page keeps constant loads in signed I range.
    constants = {}
    for plan in plans:
        for _, *args in plan:
            for arg in args:
                v = arg.addend if isinstance(arg, Address) else arg
                if v >= 2048:
                    constants.setdefault(v, len(constants) * 8)
    if len(constants) * 8 > len(PAGE_REGS) * PAGE:
        raise ValueError("Constant pool overflow")
    return constants


def _issue(plan, constants, pinned=None):
    # Each packet has at most eight inputs. Prepare all operands before issue.
    for key, *args in plan:
        if key in SYSTEM:
            yield key << 20 | 0x73
            continue
        registers = []
        for i, arg in enumerate(args):
            if pinned and arg in pinned:
                registers.append(pinned[arg])
                continue
            value = arg.addend if isinstance(arg, Address) else arg
            reg = 20 + i
            if value >= 2048:
                page, off = divmod(constants[value], PAGE)
                yield _emit(Instruction("ld", reg, PAGE_REGS[page], None, off))
            elif value:
                yield _emit(Instruction("addi", reg, 0, None, value))
            else:
                reg = 0
            if isinstance(arg, Address):
                base = 14 + arg.index
                if reg:
                    yield _emit(Instruction("add", reg, base, reg))
                else:
                    reg = base
            registers.append(reg)
        for f in PACKETS[key]:
            a = registers.pop(0)
            b = registers.pop(0) if F3[f] == 3 else 0
            yield (f << 25) | (b << 20) | (a << 15) | (F3[f] << 12) | 0x7B
        if registers:
            raise ValueError("Excess packet operands")


def _slab_code(words, body, constants, symbols, hart):
    # The 4096 slab reuses layout masks and mode words. x5 is dead after
    # dispatch. x1 returns from the slab and x6 from a distribution sequence.
    pages = (8 * len(constants) + PAGE - 1) // PAGE
    spare = (5, 31, *PAGE_REGS[pages:])
    frequent = Counter(v for _, *args in body for v in args if v >= 2048)
    pinned = {}
    for reg, (v, _) in zip(spare, frequent.most_common()):
        page, off = divmod(constants[v], PAGE)
        words.append(_emit(Instruction("ld", reg, PAGE_REGS[page], None, off)))
        pinned[v] = reg
    # Factor only identical runs of distribution packets and waits.
    routines = {}
    for shared, group in groupby(body, key=lambda row: row[0] in (44, 60)):
        rows = tuple(group)
        if shared and len(rows) >= 10:
            routines.setdefault(rows, []).append(len(words))
            words.append(0)
        else:
            words.extend(_issue(rows, constants, pinned))
    words.append(0x8067)  # jalr x0, 0(x1)
    for i, (rows, positions) in enumerate(routines.items()):
        symbols.append((4 * len(words), f"hart_{hart}_dist_{i}"))
        for pos in positions:
            words[pos] = _jump(4 * (len(words) - pos), rd=6)
        words.extend(_issue(rows, constants, pinned))
        words.append(0x30067)  # jalr x0, 0(x6)


def _resident(words, plan, constants):
    """Reuse constant operands after dispatch in straight-line 2048 kernels."""
    pages = (8 * len(constants) + PAGE - 1) // PAGE
    # x1 is free without slab calls, x5/x6 are dead after dispatch. x20..27
    # are scratch and x14..17 hold dynamic operand base addresses.
    spare = (1, 5, 6, 31, *PAGE_REGS[pages:])
    uses = Counter(
        arg for _, *args in plan for arg in args if type(arg) is int and arg >= 2048
    )
    pinned = {}
    for reg, (value, count) in zip(spare, uses.most_common()):
        if count < 2:
            break
        page, off = divmod(constants[value], PAGE)
        words.append(_emit(Instruction("ld", reg, PAGE_REGS[page], None, off)))
        pinned[value] = reg
    words.extend(_issue(plan, constants, pinned))


# Only track strides used often enough to pay for another pool constant.
_MIN_USES = 12


def _strides(plan):
    """Find repeated differences within the same packet kind and operand."""
    last = {}
    diffs = Counter()
    for key, *args in plan:
        for i, v in enumerate(args):
            if type(v) is int and v >= 2048:
                col = key, i
                if col in last:
                    delta = v - last[col]
                    if delta > 2047 or delta < -2048:
                        diffs[delta] += 1
                last[col] = v
    return diffs


def _strided_pool(plans):
    constants = _pool(plans)
    for plan in plans:
        for delta, count in _strides(plan).items():
            if count >= _MIN_USES:
                constants.setdefault(delta % (1 << 64), len(constants) * 8)
    if len(constants) * 8 > len(PAGE_REGS) * PAGE:
        raise ValueError("Constant pool overflow")
    return constants


def _strided(words, plan, constants):
    """Allocate free registers by next use for straight-line G32E8 packets.

    Keep packet inputs live until issue. For recurring strides use a register
    add instead of another constant-pool read. Addresses are still formed
    relative to x14..17 at runtime and never cached as absolute values.
    """
    pages = (8 * len(constants) + PAGE - 1) // PAGE
    spare = [1, 5, 6, 31, *PAGE_REGS[pages:], *range(20, 28)]
    last = {}
    uses = defaultdict(deque)
    diff = _strides(plan)
    code = []
    for t, (key, *args) in enumerate(plan):
        row = []
        for j, v in enumerate(args):
            x = v.addend if isinstance(v, Address) else v
            delta = 0
            if type(v) is int and x >= 2048:
                k = key, j
                if k in last and diff[v - last[k]] >= _MIN_USES:
                    delta = v - last[k]
                last[k] = v
            row.append((v, delta))
            uses[x].append(t)
            if delta:
                uses[delta].append(t)
                uses[x - delta].append(t)
        code.append((key, row))
    regs = {0: 0}

    # Evict dead values first. A small immediate only costs an ADDI, so
    # prefer keeping operands which would require an extra memory access.
    def cost(x):
        if not uses[x]:
            return 1e12
        return (uses[x][0] - t + 1) / (1 if -2048 <= x < 2048 else 12)

    def alloc():
        if spare:
            return spare.pop()
        v = max((v for v, r in regs.items() if r and r not in locked), key=cost)
        return regs.pop(v)

    def load(x):
        if x not in regs:
            near = next((v for v, r in regs.items() if r and -2048 <= x - v < 2048), 0)
            if -2048 <= x < 2048:
                near = 0
            src = regs[near]
            reg = alloc()
            if -2048 <= x - near < 2048:
                words.append(_emit(Instruction("addi", reg, src, None, x - near)))
            else:
                page, off = divmod(constants[x % (1 << 64)], PAGE)
                words.append(_emit(Instruction("ld", reg, PAGE_REGS[page], None, off)))
            regs[x] = reg
        return regs[x]

    for t, (key, row) in enumerate(code):
        if key in SYSTEM:
            words.append(key << 20 | 0x73)
            continue
        locked = set()
        packet = []
        tmp = []
        for v, d in row:
            x = v.addend if isinstance(v, Address) else v
            if d:
                if x not in regs and x - d in regs:
                    base = regs[x - d]
                    locked.add(base)
                    inc = load(d)
                    if base not in packet:
                        locked.remove(base)
                    target = alloc()
                    words.append(_emit(Instruction("add", target, base, inc)))
                    regs[x] = target
                uses[d].popleft()
                uses[x - d].popleft()
            reg = load(x)
            uses[x].popleft()
            if isinstance(v, Address):
                if reg:
                    base = reg
                    reg = alloc()
                    words.append(_emit(Instruction("add", reg, 14 + v.index, base)))
                    tmp.append(reg)
                else:
                    reg = 14 + v.index
            packet.append(reg)
            locked.add(reg)
        for f in PACKETS[key]:
            a = packet.pop(0)
            b = packet.pop(0) if F3[f] == 3 else 0
            words.append((f << 25) | (b << 20) | (a << 15) | (F3[f] << 12) | 0x7B)
        if packet:
            raise ValueError("Excess packet operands")
        spare.extend(tmp)


# Each tile keeps two disjoint 512 KiB B windows at 3 MiB and 512 KiB.
# A uses the base and 1 MiB, Y starts at 2 MiB. Only four-row streams
# have this layout. Local byte offsets are shifted left by 10.
_B_WINDOWS = (0xC0000000, 0x20000000)


def _stream_load(core, tile, slot, slab, groups, *, compact=False):
    from .xh2_te import _load_halves

    lo, wait, hi = _load_halves(core, tile, slab, groups)
    base = _B_WINDOWS[slot]
    if groups == 8 or (compact and groups == 4):
        # Two adjacent K halves, with either four or two 64 KiB blocks each.
        span = groups * 65536
        full = (
            4,
            (span - 1) << 36,
            base,
            0x4000000003000000 + (span // 16 - 1),
            lo[4],
            lo[5],
            (base << 24) + 0x562,
        )
        return [full], wait
    # The two 128 KiB reads are separated by a 128 KiB gap in the slab.
    if groups != 4:
        raise ValueError("Unexpected stream width")

    def move(row):
        delta = base - _B_WINDOWS[0]
        return (*row[:2], row[2] + delta, *row[3:6], row[6] + (delta << 24))

    return [move(lo), wait, move(hi)], (60, 0x163)


def _stream_body(core, tile, slot, groups, rows=4, *, compact=False):
    from .xh2_te import _sync, _paired_groups

    delta = _B_WINDOWS[slot] - _B_WINDOWS[0]
    for half in (0, 1):
        if half:
            if compact and groups == 4:
                # Distribution addresses use units of 1/1024 byte.
                delta -= (128 << 10) << 10
            yield (60, 7)
            yield from _sync(core, tile)
        for row in _paired_groups(core, tile, half, groups, rows):
            if row[0] == 44 and row[2] >= _B_WINDOWS[0]:
                # Adjust both source fields, leaving the zero padding alone.
                row = (*row[:2], row[2] + delta, row[3], row[4] + (delta >> 2))
            yield row


@lru_cache(None)
def _stream_constants(rows=4, *, compact=False):
    """Cover both windows and both source slabs, including the swapped MLP tail."""
    extra = []
    for core in (0, 1):
        for tile in range(4):
            for slot in (0, 1):
                for slab in (0, 1):
                    for groups in (4, 8):
                        loads, wait = _stream_load(
                            core, tile, slot, slab, groups, compact=compact
                        )
                        extra.append(
                            (
                                *loads,
                                wait,
                                *_stream_body(
                                    core, tile, slot, groups, rows, compact=compact
                                ),
                            )
                        )
    return tuple(extra)


def _stream_projection(
    words,
    plan,
    constants,
    hart,
    count,
    *,
    trim_mlp=False,
    rows=4,
    compact=False,
    alternate_reads=False,
    skip_top=False,
):
    """Convert A once. Fetch B for the next product while computing both K halves.

    x3 points into the linked IO table, x4 holds the next binding. x2
    remains the shared routine's return address. Only advance Y after store.
    """
    from .xh2_te import _compute, _sync, _load_halves

    if hart % 4:
        _strided(words, plan, constants)
        return
    core, tile = hart // 16, hart // 4 % 4
    route = (core << 25) + (tile << 23)
    signal = 0x8000000 + route
    sync = list(_sync(core, tile))
    loads = list(_load_halves(core, tile, core, 8))
    begin = plan.index(loads[0])
    start = (64, signal + 11 + core)
    launch = [*loads, *sync, start]
    done = [(64, signal + 9), (60, 7), (64, (signal if core else route) + 10), *sync]
    end = plan.index((60, 0xE5))
    store = plan[end - 1]
    if (
        plan[begin : begin + len(launch)] != launch
        or plan[end - 1 - len(done) : end - 1] != done
        or store[0] != 0
        or any(isinstance(v, Address) and v.index == 3 for row in plan for v in row)
    ):
        raise ValueError("Unexpected staged projection schedule")

    def block(i):
        # Swap the final slab of a quartet so the two cores do equal work.
        slab = 1 - core if trim_mlp and i == 3 else core
        groups = 4 if trim_mlp and i % 2 and slab else 8
        return slab, groups

    first, wait = _stream_load(core, tile, 0, core, 8)
    _strided(words, [*plan[:begin], *first, wait, *sync, start], constants)
    for i in range(count):
        slab, groups = block(i)
        body = list(_stream_body(core, tile, i % 2, groups, rows, compact=compact))
        if i == count - 1:
            if slab != core:
                target = Address(2, store[4].addend + (slab - core) * 32)
                store = (*store[:4], target, *store[5:])
            _strided(words, [*body, *done, store, *plan[end:]], constants)
            break
        # Two paired vocabulary shards share A. Their descriptors have a
        # selection binding between the fourth and fifth product.
        index = i + 1 + int(skip_top and i >= 3)
        words.extend(
            [
                _emit(Instruction("ld", 4, 3, None, 8 * index)),
                _emit(Instruction("ld", 15, 4, None, 8)),
                _emit(Instruction("srli", 15, 15, None, 6)),
            ]
        )
        read, wait = _stream_load(
            core, tile, (i + 1) % 2, *block(i + 1), compact=compact
        )
        # Keep one core issuing the next DMA at the start of this product.
        # The other starts it after the last multiply of the first K half.
        # Both still use the opposite B window and the same completion fence.
        if alternate_reads and core != i % 2:
            split = body.index(_compute(0, groups - 1, rows)) + 1
            body[split:split] = read
        else:
            body[:0] = read
        # All tiles must finish the current output and the next load before
        # swapping windows. The compute and store waits remain per product.
        _strided(
            words,
            [*body, (60, 7), *sync, store, (60, 0xE5), wait, *sync],
            constants,
        )
        words.extend(
            [
                _emit(Instruction("ld", 16, 4, None, 16)),
                _emit(Instruction("srli", 16, 16, None, 6)),
            ]
        )


def _stream_pairs(words, plan, constants, hart):
    """One independent 1024-column product per core, twice in succession."""
    from .xh2_te import _paired_groups, _sync

    if hart % 4:
        _strided(words, plan, constants)
        return
    core, tile = hart // 16, hart // 4 % 4
    sync = list(_sync(core, tile))
    # Repeat the activation conversion, without repeating launch/exit barriers.
    entry = plan[core : plan.index((60, 0xD3)) + 1]
    start = plan.index((60, 0x162)) - 1
    begin = start + 4 + len(sync)
    mid = plan.index((60, 0x163)) + 1 + len(sync)
    second = list(_paired_groups(core, tile, 1, 8, 4))
    end = plan.index((60, 0xE5))
    store = plan[end - 1 : end + 1]
    if (
        entry[: len(sync)] != sync
        or plan[begin][0] != 72
        or plan[mid : mid + len(second)] != second
        or plan[mid + len(second)][0] != 64
        or store[0][0] != 0
    ):
        raise ValueError("Unexpected split-core schedule")
    _strided(words, plan[:begin], constants)
    # x3 already includes the core's 8-byte displacement. Its next descriptor
    # is two entries away. Keep A and Y bound until the first store completes.
    words.extend(
        [
            _emit(Instruction("ld", 4, 3, None, 16)),
            _emit(Instruction("ld", 15, 4, None, 8)),
            _emit(Instruction("srli", 15, 15, None, 6)),
        ]
    )
    read, wait = _stream_load(core, tile, 1, 0, 8)
    _strided(
        words, [*read, *plan[begin:mid], *second, (60, 7), *sync, *store], constants
    )
    for reg, off in ((14, 0), (16, 16)):
        words.extend(
            [
                _emit(Instruction("ld", reg, 4, None, off)),
                _emit(Instruction("srli", reg, reg, None, 6)),
            ]
        )
    _strided(
        words,
        [
            *entry,
            *sync,
            wait,
            *sync,
            *_stream_body(core, tile, 1, 8),
            *plan[mid + len(second) :],
        ],
        constants,
    )


def _lower(words, plan, constants, symbols, hart):
    # A hart exits at SYSTEM 0xfc0. Its shared slab routine follows that exit.
    calls = []
    for row in plan:
        if row[0] == "call":
            calls.append(len(words))
            words.append(0)
        else:
            words.extend(_issue((row,), constants))
    if calls:
        symbols.append((4 * len(words), f"hart_{hart}_slab"))
        for pos in calls:
            words[pos] = _jump(4 * (len(words) - pos), rd=1)
        _slab_code(words, _body(plan), constants, symbols, hart)


def _body(plan):
    bodies = [r[1] for r in plan if r[0] == "call"]
    if any(body is not bodies[0] for body in bodies):
        raise ValueError("Expected a single shared slab per hart")
    return bodies[0] if bodies else ()


def generate(n=N):
    """Return (LOAD bytes, executable prefix size). No model or SDK input."""
    return assemble(n)[:2]


@lru_cache(maxsize=8, typed=True)
def assemble(
    n,
    *,
    rows=None,
    local_rows=False,
    prepacked=False,
    trim_rows=False,
    direct_cols=None,
    formatted=False,
    resident=False,
    strided=False,
    burst=False,
    split_cores=False,
    split_columns=False,
    staged=False,
    projections=1,
    trim_mlp=False,
    compact_mlp=False,
    alternate_reads=False,
    skip_top=False,
    worker=(),
    relative_worker=False,
    stream_pairs=False,
):
    """Include function offsets so the ELF inspector can resolve calls."""
    if (
        type(projections) is not int
        or projections not in (1, 2, 4, 8)
        or (skip_top and (projections != 8 or not worker or rows != 4))
        or (trim_mlp and projections not in (2, 4))
        or (compact_mlp and not (trim_mlp and projections == 4 and rows == 4))
        or (
            projections > 1
            and (
                not staged
                or not strided
                or rows not in (4, 16)
                or direct_cols != 2048
                or split_cores
            )
        )
    ):
        raise ValueError("Expected a linked group of full-width staged products")
    if stream_pairs and not (
        split_cores
        and staged
        and strided
        and rows == 4
        and direct_cols == 1024
        and projections == 1
    ):
        raise ValueError("Expected two staged pairs of 1024-column projections")
    if strided and not resident:
        raise ValueError("Strided operands require resident mode")
    if resident and not formatted:
        raise ValueError("Resident operands require a formatted product")
    plans = [
        list(
            program(
                h,
                n,
                rows=rows,
                local_rows=local_rows,
                prepacked=prepacked,
                trim_rows=trim_rows,
                direct_cols=direct_cols,
                formatted=formatted,
                burst=burst,
                split_cores=split_cores,
                split_columns=split_columns,
                staged=staged,
            )
        )
        for h in range(32)
    ]
    pool_plans = plans
    if trim_mlp:
        pool_plans = plans + [
            list(
                program(
                    h,
                    rows=rows,
                    local_rows=True,
                    trim_rows=True,
                    prepacked=True,
                    direct_cols=1536,
                    formatted=True,
                    burst=True,
                    staged=True,
                )
            )
            for h in range(16, 32, 4)
        ]
    if projections > 1 or stream_pairs:
        pool_plans = [*pool_plans, *_stream_constants(rows, compact=compact_mlp)]
    constants = (
        _strided_pool(pool_plans)
        if strided
        else _pool(
            [r for r in plan if r[0] != "call"] + list(_body(plan)) for plan in plans
        )
    )
    prologue = [
        Instruction("csrrs", 5, 0, None, 0xCF3),
        Instruction("srli", 5, 5, None, 24),
        Instruction("ld", 6, 5, None, IO_OFFSET),
        *(Instruction("ld", 14 + i, 6, None, i * 8) for i in range(3)),
        Instruction("ld", 17, 5, None, WORKSPACE_OFFSET),
        *(Instruction("srli", r, r, None, 6) for r in range(14, 18)),
        Instruction("csrrs", 5, 0, None, 0xCF2),
        Instruction("andi", 5, 5, None, 31),
    ]
    words = list(map(_emit, prologue))
    bases = len(words)
    pages = (8 * len(constants) + PAGE - 1) // PAGE
    words.extend([0] * (2 * pages))
    # bne skips the following JAL. x5 contains the low five hart bits.
    dispatch = len(words)
    for hart in range(32):
        words.extend(
            [
                _emit(Instruction("addi", 6, 0, None, hart)),
                _emit(Instruction("bne", None, 5, 6, 8)),
                0,
            ]
        )
    symbols = []
    calls = []
    if relative_worker and not worker:
        raise ValueError("Missing relative selection worker")
    if worker:
        control = (
            direct_cols == 32
            and staged
            and projections == 1
            and not relative_worker
            and not split_cores
        )
        if rows != 4 or (projections not in (4, 8) and not control) or trim_mlp:
            raise ValueError(
                "Expected a vocabulary stream or a staged control projection"
            )
    for hart, plan in enumerate(plans):
        if n == LARGE:
            symbols.append((4 * len(words), f"hart_{hart}"))
        pos = dispatch + hart * 3 + 2
        words[pos] = _jump(4 * (len(words) - pos))
        if worker and hart % 4:
            from .xh2_te import _barrier

            sync = list(_barrier())
            if plan[:6] != sync * 2:
                raise ValueError("Unexpected idle lane")
            _strided(words, sync, constants)
            # The worker may use the pool registers, so materialize the
            # single lane completion operand directly in its epilogue.
            if [r for r in plan[3:] if r[0] not in SYSTEM and any(r[1:])] != [
                plan[8]
            ] or plan[8][0] != 64:
                raise ValueError("Unexpected idle lane epilogue")
            if relative_worker:
                # Save the caller's shard base on idle lanes before loading
                # the stripe index into x4. These lanes do not use workspace.
                words.append(_emit(Instruction("addi", 17, 4, None, 0)))
            # Lanes 1..3 each scan one band. Lane 0 drives the projection.
            words.append(_emit(Instruction("addi", 4, 0, None, hart - 1)))
            calls.append(len(words))
            words.append(0)
            words.extend(_issue(plan[3:8], {}))
            value = plan[8][1]
            hi = (value + 2048) & ~4095
            words.append(_emit(Instruction("lui", 20, imm=hi)))
            words.append(_emit(Instruction("addi", 20, 20, None, value - hi)))
            words.extend(_issue(plan[8:], {}, {value: 20}))
        elif stream_pairs:
            _stream_pairs(words, plan, constants, hart)
        elif projections > 1:
            _stream_projection(
                words,
                plan,
                constants,
                hart,
                projections,
                trim_mlp=trim_mlp,
                rows=rows,
                compact=compact_mlp,
                alternate_reads=alternate_reads,
                skip_top=skip_top,
            )
        elif strided:
            _strided(words, plan, constants)
        elif resident:
            _resident(words, plan, constants)
        else:
            _lower(words, plan, constants, symbols, hart)
    if worker:
        for call in calls:
            words[call] = _jump(4 * (len(words) - call), 1)
        words.extend(worker)
        words.append(1 << 15 | 0x67)
    code_bytes = 4 * len(words)
    pool_start = (code_bytes + 7) & ~7
    for page in range(pages):
        pos = bases + 2 * page
        delta = pool_start + page * PAGE - 4 * pos
        hi = (delta + 2048) & ~4095
        reg = PAGE_REGS[page]
        words[pos] = hi | (reg << 7) | 0x17
        words[pos + 1] = _emit(Instruction("addi", reg, reg, None, delta - hi))
    code = struct.pack(f"<{len(words)}I", *words)
    pool = struct.pack(f"<{len(constants)}Q", *constants)
    return code + bytes(pool_start - code_bytes) + pool, code_bytes, tuple(symbols)
