"""4096 G32E8 tile. Stage A in scratch, distribute B, then stream eight output slabs."""

from .xh2_te import Address, _sync, _barrier, _prepare

# Signed events before compute, after compute and before store for each slab.
# Positive sends set the signal bit, negative entries use the local route.
_EVENTS = (
    (
        (-9, -11, 9),
        (-10, -9, 13),
        (9, 10, -9),
        (11, 9, -10),
        (-9, -12, 9),
        (10, -9, -11),
        (9, -10, -9),
        (14, 9, 10),
    ),
    (
        (9, -10, -9),
        (12, 9, 10),
        (-9, -11, 9),
        (-10, -9, -13),
        (9, 10, -9),
        (11, 9, -10),
        (-9, -12, 9),
        (10, -9, -11),
    ),
)


def _stage_a(core, tile, route):
    sources = (0, 0x80000000, 0x40000000, 0)
    dests = (0x40000000, 0, 0x80000000, 0x40000000)
    loads = (0xD2, 0xD4, 0xD7, 0xDA)
    stores = (0xD6, 0xD9, 0xDC, 0xDD)

    def load(i):
        yield from _sync(core, tile)
        if tile == 0:
            src = sources[i]
            yield (
                4,
                0x3FFFFF000000000,
                src,
                0x50000000811FFF1F,
                Address(0, (core * 4 + i) << 16),
                0x3F0000100 + (0x55 << (16 + core)),
                (src << 24) + 0x5400 + loads[i],
            )

    def store(i):
        yield from _sync(core, tile)
        dst = dests[i]
        yield (
            0,
            0x7FFFF000000000,
            dst,
            0x4000000003007FFF,
            Address(3, (tile << 16) + (core << 15) + (i << 13)),
            0x1F80,
            (dst >> 2) + 0x800 + stores[i],
        )

    signal = 0x8000000 + route
    if core:
        yield (64, signal + 11)
        yield (64, signal + 10)
    for i, (src, dst) in enumerate(zip(sources, dests)):
        if i != 1:
            yield from load(i)
        yield (60, loads[i])
        yield (
            68,
            (dst << 32) + src,
            0x400000040101FF3F,
            0x400000080101FF7F,
            0xFE0000F7FE00107,
            0x8000001140000200 + (dst << 24) + (src >> 2) + loads[i] + 1,
        )
        if i == 0:
            yield from load(1)
        else:
            yield (64, (signal + 9, (route if core else signal) + 10, route + 9)[i - 1])
            yield from store(i - 1)
        yield (60, loads[i] + 1)
        if i:
            yield (60, stores[i - 1])
    yield from store(3)
    yield (60, stores[3])
    yield (64, signal + 12)
    if not core:
        yield (64, signal + 11)
        yield (64, route + 10)
    yield (52, 2)
    yield from _barrier()
    if core:
        for event in (signal + 14, signal + 13, route + 12, route + 11, signal + 10):
            yield (64, event)
    else:
        yield (64, signal + 9)


def _stage_b(core, tile, route):
    def source(i):
        return 0x80000000 if i == 0 else 0xB0000000 if i % 2 else 0xD0000000

    def load(i):
        yield from _sync(core, tile)
        if tile == 0:
            event = 0xD2 if i == 0 else 0xD3 + (i - 1) * 18
            src = source(i)
            yield (
                4,
                0x3FF000000000,
                src,
                0x40020000897FF11F,
                Address(1, 0x7FF0008000000000 + (core << 18) + (i << 4)),
                0x3F0000100 + (0x55 << (16 + core)),
                (src << 24) + 0x5400 + event,
            )

    yield from load(0)
    yield (60, 0xD2)
    for i in range(8):
        if i < 7:
            yield from load(i + 1)
        src = source(i)
        dst = 0xA0000000 if i == 0 else 0x80000000
        ev = 0xD4 + i * 18 - int(i == 7)
        yield (
            68,
            (dst << 32) + src,
            0x800002000107FF07,
            0x400000010107FF0F,
            0xFE0000F7FE00107,
            0x8000001140000200 + (dst << 24) + (src >> 2) + ev,
        )
        yield (60, ev)
        if i == 1 and not core:
            yield (64, 0x8000000 + route + 10)
        yield from _sync(core, tile)
        dest = (i << 60) + (tile << 57)
        for p in range(4):
            peer = ((-p if tile % 2 else p) - tile) % 4
            local = peer == tile
            yield (
                32,
                0,
                dest + dst + (peer << 22),
                0,
                peer,
                0x84000002031700FF,
                0x44000040031700FF,
                4 if local else 0x40004,
                (dest >> 8)
                + (dst >> 2)
                + (peer << 20)
                + ev
                + 1
                + tile
                + (0x200 if local else 0x400),
            )
        if i != 7:
            yield (60, ev - 1)
        yield (60, ev + 1 + tile)
        for step in (1, 2, 3):
            other = (tile - step) % 4
            yield (60, ev + 1 + other)
            yield (64, 0x8000000 + (core << 25) + (other << 23) + ev + 5 + tile)
            yield (60, ev + 5 + (tile + step) % 4)
    if core:
        yield (64, 0x8000000 + route + 11)


def _slab(core, tile):
    for quarter in range(4):
        for j in range(16):
            yield from _prepare(core, tile, quarter, j // 2, j % 2, large=True)
            if j:
                yield (60, 7)
            yield (
                8,
                (0x2A000010000040 + (j << 38)) if quarter else 0,
                0xA800000000000000
                + (j << 48)
                + ((0xA8000000 + (j << 16)) if quarter else 0),
                0x100000400000100,
                0x100000403FF001F,
                0x10000000001C900
                + (0x4000000000000000 if quarter else 0)
                + (quarter << 43)
                + ((j % 2) << 57),
                0x35A8001420000207 + (j << 40) + (quarter << 16),
            )
        if quarter != 3:
            yield (60, 7)


def active(core, tile):
    route = (core << 25) + (tile << 23)

    def control(event):
        return (64, route + abs(event) + (0x8000000 if event > 0 else 0))

    yield from _stage_a(core, tile, route)
    yield from _stage_b(core, tile, route)
    body = tuple(_slab(core, tile))
    for i, (before, after, write) in enumerate(_EVENTS[core]):
        yield from _sync(core, tile)
        yield (
            4,
            0x7FFFF000000000,
            0x80000000,
            0x4000000003007FFF,
            Address(3, (tile << 16) + (i << 13)),
            (tile << 52) + 0x3F0000100 + (1 << (16 + 2 * tile + core)),
            0x80000000000562 + 2 * i,
        )
        yield (60, 0x162 + 2 * i)
        yield control(before)
        yield ("call", body)
        yield control(after)
        yield (60, 7)
        yield control(write)
        yield from _sync(core, tile)
        yield (
            0,
            0x3F1FF000080,
            0xA8000000,
            0x40080000491FFF03,
            Address(2, 0xF0000400000000 + (i << 16) + core * 64 + tile),
            0x1F80,
            0x16A000963 + 2 * i,
        )
        yield (60, 0x163 + 2 * i)
    yield control(9 if core else -13)
    yield (52, 2)
    yield from _barrier()
    for event in (-14, -10, -9):
        yield control(event)
