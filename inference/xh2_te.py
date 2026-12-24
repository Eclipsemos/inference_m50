"""Two-core XH2 G32E8 schedules for native FP16 square products."""

from typing import NamedTuple

N = 2048
LARGE = 4096
MATRIX_BYTES = 2 * N * N
WORK_BYTES = N * N


class Address(NamedTuple):
    """Index into A, B, Y, scratch. Offsets and flags use descriptor units."""

    index: int
    addend: int


def _sync(core, tile):
    """Each tile signals its three peers and waits for the complementary events."""
    for i in range(4):
        if i == tile:
            for other in range(4):
                if other != tile:
                    yield (64, 0x8000000 + (core << 25) + (other << 23) + 0x13 + tile)
        else:
            yield (60, 0x13 + i)


def _barrier():
    yield (0xFD0,)
    yield (57, 0, 0, 0)
    yield (0xF20,)


def _exchange(tile):
    # Odd tiles visit peers in the opposite direction. Keep the local form.
    for i in range(4):
        peer = ((-i if tile % 2 else i) - tile) % 4
        local = peer == tile
        yield (
            32,
            0,
            0xC000000080000000 + (tile << 56) + (peer << 22),
            0,
            peer,
            0x82000001037300FF,
            0x42000040037300FF,
            4 if local else 0x40004,
            0xC00000200000D5
            + (tile << 48)
            + (peer << 20)
            + tile
            + (0x200 if local else 0x400),
        )


def _layout(mask, half, block, i, large):
    # Six trans_layout descriptors per producer block. The last is shorter.
    off = ((half << 28) + i * 0x3000000) * (2 if large else 1) + (block << 16)
    slot = (i % 4) * 0xC0000000000000
    base = 0xA000000000000000 if large else 0xC0000000
    tail = i == 5
    return (
        40,
        base + slot + off,
        0x40004018063F1001 if tail else 0x4000401806BF1001,
        (0x400000010203F003 if tail else 0x40000001020BF003) + (large << 32),
        mask,
        (slot >> 8) + (0xA0000240000239 if large else 0x270000239) + (off >> 2) + i % 2,
    )


def _prepare(
    core,
    tile,
    half,
    block,
    parity,
    large=False,
    *,
    formatted=False,
    reuse_padding=False,
):
    # Tiles 0/1 and 2/3 alternate issuing the layout and distribution packets.
    # Both sides observe the same sequence of twelve completion events.
    mask = (0x100 + (1 << (tile * 2 + core))) << 48
    base = 0xA0000000 if large else 0
    # Staged B loads never overwrite the padding source or either padding
    # destination. Clear the source once, then fan it out to both slots.
    event = 0x37 + parity
    if block == 0 and (not reuse_padding or (not half and not parity)):
        yield (
            72,
            0,
            0,
            0,
            base << 32,
            0x400000000300000F,
            0x300000F,
            0x16A,
            0x2000000800000200 + event,
        )
        yield (60, event)
    if block == 0 and (not reuse_padding or not half):
        yield (
            44,
            0x400000000300000F,
            base,
            mask + 0x41 + parity * 32,
            0x1200800000400 + (base >> 2) + event,
        )
        yield (60, event)
    producer = tile // 2 == parity
    if producer and not formatted:
        yield _layout(mask, half, block, 0, large)
        yield _layout(mask, half, block, 1, large)
    shared = (0x100 + (0x11 << (core + 2 * (tile % 2)))) << 48
    for row in range(3):
        if producer and not formatted:
            yield (60, 0x39)
            yield (60, 0x3A)
            if row < 2:
                for i in range(2 * row + 2, 2 * row + 4):
                    yield _layout(mask, half, block, i, large)
        for col in (0, 2, 1, 3):
            event = 0x3B + parity * 48 + (tile % 2) * 12 + col * 3 + (0, 2, 1)[row]
            if producer:
                lane = (0, 2, 1, 3)[col] + 4 * (row % 2)
                addr = base + lane * 0x600000
                if formatted:
                    # Six K slices per 1024 rows (5 x 192, 1 x 64).
                    # Read each half-slice directly from the B load destination.
                    index = 2 * row + col % 2
                    offset = 65536 * (half * 4 + block) + 12288 * index
                    offset += (lane % 2) * (2048 if index == 5 else 6144)
                    addr = 0xC0000000 + (offset << 10)
                yield (
                    44,
                    0x400000004201F003 if row == 2 and col % 2 else 0x400000004205F003,
                    addr,
                    shared + (0x40 << col) + 1 + parity * 32,
                    (0, 0xC00000000000, 0x600000000000)[row]
                    + 0x2000000400
                    + (addr >> 2)
                    + event,
                )
            yield (60, event)


def _burst(rows):
    """Issue the twelve independent preformatted B transfers before their waits."""
    rows = list(rows)
    # Producer packets use distinct event IDs. Non-producers only wait.
    if len(rows) < 24:
        yield from rows
        return
    sends, waits = rows[-24::2], rows[-23::2]
    if (
        any(
            send[0] != 44 or wait != (60, send[-1] & 255)
            for send, wait in zip(sends, waits, strict=True)
        )
        or len(set(waits)) != 12
    ):
        raise ValueError("Unexpected B distribution events")
    yield from rows[:-24]
    yield from sends
    yield from waits


def _compute(half, j, rows=None):
    # Six operand words for funct7 = 10, 9, 8. Fixed mode fields apply only
    # to the observed G32E8 layout. Do not extrapolate these to other sizes.
    return (
        8,
        (0x20000010000020 + (j << 38)) if half else 0,
        0x8000000000000000 + (j << 48) + (half * (0x80000000 + (j << 16))),
        0x100000200000100,
        0x100000202F1F03F if rows is None else 0x100000202F00000 + rows - 1,
        0x8000000001C900 + half * 0x4000080000000000 + ((j % 2) << 57),
        0x3580001410000207 + (j << 40) + (half << 16),
    )


def _load_halves(core, tile, slab, groups, *, split_columns=False):
    """Load only complete 256-column blocks, retaining the original half pitch."""
    span = (groups // 2) * 65536
    # Both cores read the same slab. Core 1 starts two 64 KiB blocks later.
    offset = core * 2048 if split_columns else 0
    for half in range(2):
        addr = 0xC0000000 + (half << 28)
        yield (
            4,
            (span - 1) << 36,
            addr,
            0x4000000003000000 + (span // 16 - 1),
            Address(1, ((slab * 4 + tile) << 13) + (half << 12) + offset),
            (tile << 52) + 0x3F0000100 + (1 << (16 + 2 * tile + core)),
            (addr << 24) + 0x562 + half,
        )
        if not half:
            yield (60, 0x162)


def _paired_groups(core, tile, half, groups, rows):
    """Use independent even/odd destinations before waiting for distribution."""
    for j in range(0, groups, 2):
        even, odd = [
            list(
                _burst(
                    _prepare(
                        core, tile, half, j // 2, p, formatted=True, reuse_padding=True
                    )
                )
            )
            for p in (0, 1)
        ]
        yield from even[:-12]
        if j:
            # The previous odd computation must finish before its slot is reused.
            yield (60, 7)
        yield from odd[:-12]
        yield from even[-12:]
        yield _compute(half, j, rows)
        yield from odd[-12:]
        yield (60, 7)
        yield _compute(half, j + 1, rows)


def _active(
    core,
    tile,
    rows=None,
    *,
    local_rows=False,
    prepacked=False,
    trim_rows=False,
    direct_cols=None,
    formatted=False,
    burst=False,
    split_cores=False,
    split_columns=False,
    staged=False,
):
    route = (core << 25) + (tile << 23)
    signal = 0x8000000 + route
    if core:
        yield (64, signal + 9)
    base_core = 0 if direct_cols is not None and direct_cols <= 1024 else core
    # DeltaNet reads only the first 32 columns. The even slot alone
    # produces the first 128 columns. Tiles 0/1 supply its weights to
    # all four tiles. Keep both K halves and all inter-tile barriers.
    control = staged and rows == 4 and direct_cols == 32
    load_weights = not control or tile < 2
    groups = 8
    if direct_cols is not None:
        width = 512 if split_columns else min(1024, direct_cols - 1024 * base_core)
        groups = 2 * ((width + 255) // 256)
    for index in (0, 1):
        if index and prepacked:
            # With one physical B slab the other core mirrors core 0 into
            # unused columns. Every tile participates in the same barriers.
            direct = direct_cols is not None
            yield from _sync(core, tile)
            if staged:
                if load_weights:
                    yield from _load_halves(
                        core, tile, base_core, groups, split_columns=split_columns
                    )
                yield from _sync(core, tile)
                continue
            yield (
                4,
                0x7FFFF000000000,
                0xC0000000 if direct else 0x80000000,
                0x4000000003007FFF,
                Address(1, (base_core * 4 + tile) << 13),
                (tile << 52) + 0x3F0000100 + (1 << (16 + 2 * tile + core)),
                0xC0000000000562 if direct else 0x80000000000562,
            )
            yield (60, 0x162)
            yield from _sync(core, tile)
            continue
        # For narrow products both cores can hold the same A rows at 1 MiB.
        local = local_rows and index == 0
        height = max(4, rows) if local else 1024
        # First convert A to scratch. After the barrier convert B and reload A.
        # Address addends are in 64-byte units, mixed with fixed mode flags.
        yield from _sync(core, tile)
        if tile == 0:
            yield (
                4,
                (height * 4096 - 1) << 36,
                0,
                0x500000008100001F + ((height * 8 - 1) << 8),
                Address(index, 0 if local else core << 16),
                0x3F0000100 + (0x55 << (16 + core)),
                0x54D2,
            )
        yield (60, 0xD2)
        if index and not local_rows:
            yield from _sync(core, tile)
            yield (
                4,
                0xFFFFF000000000,
                0x40000000,
                0x400000000300FFFF,
                Address(3, tile << 14),
                (tile << 52) + 0x3F0000100 + (1 << (16 + 2 * tile + core)),
                0x400000000004D3,
            )
        yield (
            68,
            (index + 1) << 62,
            0x800001000103FF1F if index else 0x400000020100001F + ((height - 1) << 8),
            0x400000040100003F + ((height - 1) << 8),
            0xFE0000F7FE00107,
            0x80400011400002D3 + (index << 54) + index,
        )
        yield (60, 0xD3 + index)
        yield from _sync(core, tile)
        if index == 0 and not local:
            yield (
                0,
                0x7FFFF000000000,
                0x40000000,
                0x4000000003007FFF,
                Address(3, (tile << 14) + (core << 13)),
                0x1F80,
                0x100008D4,
            )
            yield (60, 0xD4)
        if index == 0:
            yield (64, signal + 10)
            if not core:
                yield (64, signal + 9)
            yield (52, 2)
            yield from _barrier()
            if core:
                yield (64, signal + 11)
                yield (64, route + 10)
            yield (64, route + 9)
    if direct_cols is None:
        yield from _exchange(tile)
        if not local_rows:
            yield (60, 0xD3)
        yield (60, 0xD5 + tile)
        for step in (1, 2, 3):
            other = (tile - step) % 4
            yield (60, 0xD5 + other)
            yield (64, 0x8000000 + (core << 25) + (other << 23) + 0xD9 + tile)
            yield (60, 0xD9 + (tile + step) % 4)
    yield (64, signal + 11 + core)
    for half in range(2):
        if staged:
            if half:
                if load_weights:
                    yield (60, 0x163)
                yield from _sync(core, tile)
            if control:
                yield from _burst(
                    _prepare(core, tile, half, 0, 0, formatted=True, reuse_padding=True)
                )
                yield _compute(half, 0, rows)
            else:
                yield from _paired_groups(core, tile, half, groups, rows)
        else:
            for j in range(groups):
                transfers = _prepare(
                    core, tile, half, j // 2, j % 2, formatted=formatted
                )
                yield from (_burst(transfers) if burst else transfers)
                if j:
                    yield (60, 7)
                yield _compute(half, j, rows)
        if not half:
            yield (60, 7)
    yield (64, signal + 9)
    yield (60, 7)
    yield (64, (signal if core else route) + 10)
    yield from _sync(core, tile)
    # Both descriptors carry the same row count minus one. The local row
    # stride stays 512 bytes per tile and the DDR pitch stays 4096 bytes.
    last = (max(4, rows) if trim_rows else N) - 1
    yield (
        0,
        0x3F000000040 + (last << 24),
        0x80000000,
        0x4004000049000703 + (last << 12),
        Address(2, 0x70000400000000 + (0 if split_cores else 32 * core) + tile),
        0x1F80,
        0x1600008E5,
    )
    yield (60, 0xE5)
    if not core:
        yield (64, signal + 12)
        yield (64, signal + 10)
    yield (64, route + 9)
    yield (52, 2)
    yield from _barrier()
    for event in (12, 11, 10):
        yield (64, route + event)


def program(
    hart,
    n=N,
    *,
    rows=None,
    local_rows=False,
    prepacked=False,
    trim_rows=False,
    direct_cols=None,
    formatted=False,
    burst=False,
    split_cores=False,
    split_columns=False,
    staged=False,
):
    """Emit packets, SYSTEM immediates and shared slab calls in hart order."""
    if type(hart) is not int or not 0 <= hart < 32:
        raise ValueError("Expected XH2 hart 0..31")
    if type(n) is not int or n not in (N, LARGE):
        raise ValueError("Expected native tile size 2048 or 4096")
    if rows is not None and (
        n != N or type(rows) is not int or rows not in (1, 4, 8, 16, 32, 64)
    ):
        raise ValueError("Unsupported small-row tensor schedule")
    if staged and (
        not burst
        or rows not in (4, 16)
        or direct_cols not in (32, 512, 1024, 1536, 2048)
    ):
        raise ValueError("Expected a supported staged Qwen product")
    if split_columns and (
        not staged or split_cores or direct_cols != 1024 or rows != 4
    ):
        raise ValueError("Split columns require a staged 4 x 1024 output")
    if split_cores and (not burst or direct_cols not in (512, 1024)):
        raise ValueError("Split cores require a narrow preformatted product")
    if burst and not formatted:
        raise ValueError("Burst distribution requires preformatted B")
    if formatted and direct_cols is None:
        raise ValueError("Formatted weights require direct columns")
    if direct_cols is not None and (
        not prepacked
        or not trim_rows
        or type(direct_cols) is not int
        or not 1 <= direct_cols <= N
    ):
        raise ValueError(
            "Direct weight layout requires prepacked trimmed rows and 1..2048 columns"
        )
    if trim_rows and not local_rows:
        raise ValueError("Trimmed rows require a local-row kernel")
    if prepacked and not local_rows:
        raise ValueError("Prepacked weights require local rows")
    if local_rows and rows is None:
        raise ValueError("Local input requires a narrow row count")
    core, tile, lane = hart // 16, hart // 4 % 4, hart % 4
    if lane:
        yield from _barrier()
        yield from _barrier()
    elif n == LARGE:
        from .xh2_te_large import active

        yield from active(core, tile)
    else:
        yield from _active(
            core,
            tile,
            rows,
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
    yield (0xF00,)
    yield (0xFF0,)
    if lane:
        yield (64, 0x8000000 + (core << 25) + (tile << 23) + 0xCE + lane)
    yield (57, 0, 0, 0)
    yield (0xF20,)
    if not lane:
        for event in (0xCF, 0xD0, 0xD1):
            yield (60, event)
    yield (0xFF0,)
    yield (57, 0, 0, 0)
    yield (0xF20,)
    yield (0xFD0,)
    yield (0xFC0,)


def schedule(hart, n=N):
    """Expand calls for inspection of the dynamic command stream."""
    for row in program(hart, n):
        if row[0] == "call":
            yield from row[1]
        else:
            yield row
