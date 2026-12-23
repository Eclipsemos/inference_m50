"""Single-row G32E8 W4A16, W8A16 and W16A16 projection schedules for the two measured M50 shapes."""

from .xh2_te import Address, _barrier, _sync


def _mask(core, tile):
    return (0x100 + (1 << (2 * tile + core))) << 48


def _exchange(core, tile, groups):
    # Each pair of tiles shares a 128-channel stripe of the converted input.
    for i in range(2):
        half = i ^ (tile & 1)
        dst = (tile & 1) * 2 + half
        src = 0x8000000 + (half << 16)
        offset = (tile // 2) << 16
        shape = 0x4000000083030003
        yield (
            40,
            (offset << 32) + src,
            shape,
            shape,
            _mask(core, dst),
            (offset << 24)
            + 0x140000000
            + (src >> 2)
            + (0x200 if dst == tile else 0x400)
            + 0xD5
            + tile,
        )
    yield (60, 0xD4)
    if core and groups == 32:
        yield (64, 0xA00000B + (tile << 23))
        return
    yield (64, ((1 - core) << 27) + (core << 25) + (tile << 23) + 9)


def _ready(core, tile):
    # Events 0xD5..0xDC wait for completion. Values 0..3 notify a peer.
    events = (
        (0xD5, 0xDA, 0xD7, 2),
        (0xD5, 0, 0xDB, 0xDC, 0xD7, 2),
        (0xD6, 1, 0xD9, 0xD8, 3, 0xDA),
        (0xD8, 0xD6, 1, 0xDB),
    )
    for e in events[tile]:
        if e >= 4:
            yield (60, e)
        else:
            yield (64, 0x8000000 + (core << 25) + (e << 23) + 0xD9 + tile)
    yield (60, 0xE5)


def _load(core, index, block, bits):
    # Two pairs of tiles per core, alternating three local buffers.
    # With packed nibbles the load expands 16 KiB into the same 32 KiB slot.
    shift = 11 if bits == 4 else 12
    mode = 0x9C00001F0000100 if bits == 4 else 0x3F0000100
    slot = index % 3
    addr = 0x8000000 + slot * 0x4C80000
    for pair in range(2):
        event = 0xA4 + 2 * slot - pair
        yield (
            4,
            0x3FFF001000100 if bits == 4 else 0x7FFF001000200,
            addr,
            0x4120000003100FFF,
            Address(
                1,
                0x10000000000000
                + (min(bits, 8) << 39)
                + (block << shift)
                + (pair << (shift - 1)),
            ),
            mode + (5 << (16 + 4 * pair + core)),
            (addr << 24) + 0x401400 + event,
        )


def _metadata(core, tile, index, block, groups, *, wide=False):
    # Bias and exponent fragments share the final part of each rolling buffer.
    base = 0xC800000 + (index % 3) * 0x4C80000
    bias = 0x18000000 + (groups << 20) + (block << (16 if wide else 17))
    yield (
        40,
        (base << 32) + bias,
        0x4000000483030003 if wide else 0x4000000483030007,
        0x4000000003030003 if wide else 0x4000000003030007,
        _mask(core, tile),
        (base << 24) + (bias >> 2) + 0x2AA,
    )
    yield (60, 0xAA)
    out = base + (0x280000 if tile % 2 else 0x40000)
    for half in (1, 0):
        src = 0x18000000 + (block << 20) + (half << 19)
        dst = 2 * half + tile // 2
        event = 0xAE - tile if half else 0xAF + tile
        yield (
            40,
            (out << 32) + src + 0x24,
            0x4000C00483210005,
            0x400000018302000B,
            _mask(core, dst),
            (out << 24)
            + (src >> 2)
            + 0x240000000
            + (0x200 if tile == dst else 0x400)
            + event,
        )
    event = (0xAF, 0xB1, 0xAD, 0xAB)[tile]
    yield (60, event)
    yield (60, event + 1)


def _distribute(core, tile, index):
    addr = 0x8000000 + index % 3 * 0x4C80000
    for j in range(8):
        lane = j % 4
        target = _mask(core, tile) + (0x40 << lane) + 1 + (index % 2) * 32
        if j < 4:
            src = addr + 0x900 + lane % 2 * 0x600000 + lane // 2 * 0x2400000
            shape = 0x400000600302017F
            tag = 0x800000000
        else:
            src = addr + 0x4800000 + lane * 0x120000
            shape = 0x4000000003000047
            tag = 0x1200800000000
        yield (44, shape, src, target, tag + ((src & ~0x3FFF) >> 2) + 0x437 + j)
        if j == 2:
            yield (60, 0x37)
    for event in range(0x38, 0x3F):
        yield (60, event)


def _active(core, tile, groups, bits):
    # W16 uses twice as many 128-column blocks for the same output.
    wide = bits == 16
    span = groups * (2 if wide else 1)
    route = (core << 25) + (tile << 23)
    signal = route + 0x8000000
    mask = 0x3F0000100 + (0x55 << (16 + core))
    if core:
        yield (64, signal + 10)
        if groups == 4:
            yield (64, signal + 9)
    yield from _sync(core, tile)
    if not tile:
        yield (4, 0x7FF000000000, 0, 0x400000008303001F, Address(0, 0), mask, 0x54D2)
    yield (60, 0xD2)
    yield (
        68,
        0x800000000000000,
        0x400000000300001F,
        0x400000000300001F,
        0xFE0000F7FE00107,
        0x85080011400002D3,
    )
    yield from _sync(core, tile)
    if not tile:
        bias = 0x18000000 + (span << 20)
        yield (
            4,
            ((groups << 9) - 1) << 36,
            bias,
            0x4000000003000000 + (groups << 5) - 1,
            Address(2, 0),
            mask,
            (bias << 24) + (groups << 14) + 0x14D4,
        )
    yield (60, 0xD3)
    yield from _sync(core, tile)
    yield from _exchange(core, tile, groups)
    yield from _sync(core, tile)
    if not tile:
        yield (
            4,
            ((span << 12) - 1) << 36,
            0x18000000,
            0x4000000003000000 + (span << 8) - 1,
            Address(3, 0),
            mask,
            0x180000000014E5 + (span << 17),
        )
    yield from _ready(core, tile)
    for i in range(span):
        yield from _sync(core, tile)
        if not i:
            if not tile:
                yield from _load(core, 0, span - 1, bits)
            yield from _metadata(core, tile, 0, span - 1, span, wide=wide)
            yield from _sync(core, tile)
        yield (60, 0xA4 + 2 * (i % 3) - tile // 2)
        if not tile and i + 1 < span:
            yield from _load(core, i + 1, span - 2 - i, bits)
        yield from _distribute(core, tile, i)
        if i + 1 < span:
            yield from _metadata(core, tile, i + 1, span - 2 - i, span, wide=wide)
        if i:
            yield (60, 7)
        block = span - 1 - i
        yield (
            8,
            0x400000000,
            0x2000000000000000 + (block << (48 if wide else 49)),
            0,
            0x3F00000,
            (0x1C900 if wide else 0x3C900) + ((i % 2) << 57),
            0x3520001540000A07 + (block << 40)
            if wide
            else 0x3520001540000207 + (block << 41),
        )
    yield (60, 7)
    if groups == 32:
        yield (64, signal + 10 - core)
    yield from _sync(core, tile)
    shape = 0x4000000043070003 if groups == 4 else 0x400000004203F003
    yield (
        0,
        0x3F000000000,
        0x20000000,
        shape,
        Address(4, ((2 * groups - 1) << 52) + (4 << 32) + (core * groups * 8) + tile),
        0x1F80,
        0x1480008E6,
    )
    yield (60, 0xE6)
    if groups == 4 or not core:
        yield (64, signal + 11)
    if groups == 32:
        yield (64, route + 10)
    elif not core:
        yield (64, signal + 10)
        yield (64, route + 9)
    yield (52, 2)
    yield from _barrier()
    yield (64, route + 11)
    yield (64, route + (10 if groups == 4 else 9))


def program(hart, columns, *, bits=8):
    if (
        type(bits) is not int
        or bits not in (4, 8, 16)
        or (bits == 16 and columns != 2048)
        or type(hart) is not int
        or not 0 <= hart < 32
        or type(columns) is not int
        or columns not in (2048, 16384)
    ):
        raise ValueError("Expected a supported single row and hart")
    core, tile, lane = hart // 16, hart // 4 % 4, hart % 4
    if not lane:
        yield from _active(core, tile, columns // 512, bits)
    else:
        yield from _barrier()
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
