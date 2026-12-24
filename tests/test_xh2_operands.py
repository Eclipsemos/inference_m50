"""Check all packet operands after register allocation, including dynamic IO."""

import unittest
from inference import xh2_te_codegen as cg
from inference.xh2_te_codegen import PAGE_REGS, PACKETS, Address
from conversion.qwen35_layout import product
from conversion.graph import _layout


def replay(words, const, count=1, *, skip_top=False):
    mem = {v: k for k, v in const.items()}
    regs = {0: 0, 14: 123456, 15: 654321, 16: 111111, 17: 222222}
    for j in range((len(mem) + 255) // 256):
        regs[PAGE_REGS[j]] = j * 2048
    result = []
    args = []
    regs[3] = 1 << 20
    for j in range(1, count):
        table = (2 << 20) + j * 64
        mem[regs[3] + 8 * (j + int(skip_top and j >= 4))] = table
        mem[table] = (123456 + 10000 * j) * 64
        mem[table + 8] = (654321 + 100000 * j) * 64
        mem[table + 16] = (111111 + 10000 * j) * 64
    pc = 0
    budget = len(words) * count
    while 0 <= pc < len(words):
        if budget <= 0:
            raise ValueError("Non-terminating projection loop")
        budget -= 1
        op, d, a, b, i = cg.decode(words[pc])
        pc += 1
        if op == "ld":
            regs[d] = mem[regs[a] + i]
        elif op == "addi":
            regs[d] = regs[a] + i
        elif op == "add":
            regs[d] = regs[a] + regs[b]
        elif op == "srli":
            regs[d] = regs[a] >> i
        elif op == "beq":
            if regs[a] == regs[b]:
                pc += i // 4 - 1
        elif op == "jal" and d == 0:
            pc += i // 4 - 1
        elif op == "custom":
            args.append(regs[a])
            if b is not None:
                args.append(regs[b])
            if i in PACKETS:
                result.append((i, *args))
                args = []
        elif op == "system_ext":
            result.append((i,))
        else:
            raise ValueError(op)
    return result


class OperandTests(unittest.TestCase):
    def test_dynamic_operands(self):
        for n in (1, 257, 1024, 1025, 1536, 2048):
            for chunk in (1, 4, 8, 16):
                plans = [
                    list(
                        cg.program(
                            h,
                            2048,
                            rows=4 * chunk,
                            local_rows=True,
                            trim_rows=True,
                            prepacked=True,
                            direct_cols=n,
                            formatted=True,
                        )
                    )
                    for h in range(32)
                ]
                const = cg._strided_pool(plans)
                for p in plans:
                    words = []
                    cg._strided(words, p, const)
                    expected = [
                        tuple(
                            v.addend + (123456, 654321, 111111, 222222)[v.index]
                            if isinstance(v, Address)
                            else v
                            for v in row
                        )
                        for row in p
                    ]
                    actual = [
                        tuple(v % (1 << 64) for v in row)
                        for row in replay(words, const)
                    ]
                    self.assertEqual(expected, actual)
                if n == 2048 and chunk == 1:
                    before, after = [], []
                    cg._resident(before, plans[0], cg._pool(plans))
                    cg._strided(after, plans[0], const)

                    def loads(seq):
                        return sum(cg.decode(i).op == "ld" for i in seq)

                    self.assertLess(loads(after), loads(before) // 2)

    def _stream_packets(self, rows, *, compact=False):
        """Resolve each distribution back to DDR, independent of DMA grouping."""
        ready = {}
        pending = {}
        events = []
        reads = []
        for row in rows:
            op = row[0]
            if op == 4 and row[2]:
                _, length, dst, shape, src, mask, signal = row
                n = (length >> 36) + 1
                self.assertIn(n, (128 << 10, 256 << 10, 512 << 10))
                self.assertEqual(shape, 0x4000000003000000 + n // 16 - 1)
                self.assertEqual(length, (n - 1) << 36)
                self.assertEqual(signal >> 24, dst)
                event = signal & 511
                self.assertIn(event, (0x162, 0x163))
                self.assertNotIn(event, pending)
                self.assertEqual(signal & 0xFFFFFF, 0x400 + event)
                self.assertIn(dst, (0x20000000, 0x30000000, 0xC0000000, 0xD0000000))
                local = dst >> 10
                self.assertLessEqual(local % (512 << 10) + n, 512 << 10)
                blocks = {}
                for j in range(0, n, 2048):
                    ready.pop(local + j, None)
                    # The second 128 KiB of a compact transfer is a copy
                    # of the next live range at the original 256 KiB pitch.
                    offset = j
                    if compact and n == 256 << 10 and j >= 128 << 10:
                        offset += 128 << 10
                    blocks[local + j] = 64 * src + offset
                    reads.append((64 * src + offset, mask))
                pending[event] = blocks
            elif op == 60 and row[1] in (0x162, 0x163):
                ready.update(pending.pop(row[1]))
            elif op == 44 and row[2]:
                _, shape, src, mask, signal = row
                n = 2048 if shape == 0x400000004201F003 else 6144
                local = src >> 10
                start = ready[local]
                for j in range(0, n, 2048):
                    self.assertEqual(ready[local + j], start + j)
                events.append((op, shape, start, mask, signal - (src >> 2)))
            elif op in (0, 4, 8, 44, 68, 72) or row in ((60, 7), (60, 0xE5)):
                events.append(row)
        self.assertFalse(pending)
        return reads, events

    def test_streamed_split_pairs(self):
        opts = dict(
            rows=4,
            local_rows=True,
            trim_rows=True,
            prepacked=True,
            direct_cols=1024,
            formatted=True,
            burst=True,
            staged=True,
            split_cores=True,
        )
        plans = [list(cg.program(h, **opts)) for h in range(32)]
        pool = cg._strided_pool(plans + list(cg._stream_constants()))
        for h, plan in enumerate(plans):
            words = []
            cg._stream_pairs(words, plan, pool, h)
            # The linker has already picked the core. Skip the other core's
            # descriptor and bind all three new addresses from entry two.
            actual = replay(words, pool, 3)
            expected = []
            for j in (0, 2):
                base = 123456 + 10000 * j, 654321 + 100000 * j, 111111 + 10000 * j
                expected.extend(
                    tuple(
                        v.addend + base[v.index] if isinstance(v, Address) else v
                        for v in row
                    )
                    for row in plan
                )
            self.assertEqual(
                self._stream_packets(actual), self._stream_packets(expected)
            )
            self.assertEqual(actual.count((0xFC0,)), 1)
        for invalid in ({"split_cores": False}, {"rows": 16}, {"direct_cols": 512}):
            with self.assertRaises(ValueError):
                cg.assemble(
                    2048,
                    resident=True,
                    strided=True,
                    stream_pairs=True,
                    **(opts | invalid),
                )

    def test_streamed_operands(self):
        for rows in (4, 16):
            with self.subTest(rows=rows):
                self._check_streamed_operands(rows)
        self._check_streamed_operands(4, compact=True)

    def _check_streamed_operands(self, rows, *, compact=False):
        opts = dict(
            rows=rows,
            local_rows=True,
            trim_rows=True,
            prepacked=True,
            direct_cols=2048,
            formatted=True,
            burst=True,
            staged=True,
        )
        plans = [list(cg.program(h, **opts)) for h in range(32)]
        tails = [
            list(cg.program(h, **(opts | dict(direct_cols=1536)))) for h in range(32)
        ]
        for count, trim in ((2, False), (4, False), (8, False), (2, True), (4, True)):
            if compact and (count, trim) != (4, True):
                continue
            pool = cg._strided_pool(
                plans
                + (tails[16::4] if trim else [])
                + list(cg._stream_constants(opts["rows"], compact=compact))
            )
            for h, plan in enumerate(plans):
                words = []
                cg._stream_projection(
                    words,
                    plan,
                    pool,
                    h,
                    count,
                    trim_mlp=trim,
                    rows=opts["rows"],
                    compact=compact,
                )
                actual = replay(words, pool, count)
                if not trim or compact:
                    alternate = []
                    cg._stream_projection(
                        alternate,
                        plan,
                        pool,
                        h,
                        count,
                        trim_mlp=trim,
                        rows=opts["rows"],
                        compact=compact,
                        alternate_reads=True,
                    )
                    shifted = replay(alternate, pool, count)
                    self.assertEqual(
                        self._stream_packets(shifted, compact=compact),
                        self._stream_packets(actual, compact=compact),
                    )
                    if h % 4 == 0:
                        # Next-product loads must alternate between the start
                        # and midpoint, including compact half-width products.
                        progress = []
                        multiplies = 0
                        for row in shifted:
                            if row[0] == 4 and row[2] in cg._B_WINDOWS:
                                progress.append(multiplies)
                            elif row[0] == 8:
                                multiplies += 1
                            elif row[0] == 0:
                                multiplies = 0
                        core = h // 16
                        self.assertEqual(
                            progress,
                            [0]
                            + [
                                (4 if trim and i == 1 and core else 8)
                                if core != i % 2
                                else 0
                                for i in range(count - 1)
                            ],
                        )
                if compact and h % 4 == 0:
                    self.assertEqual(sum(r[0] == 4 and bool(r[2]) for r in actual), 4)

                # Resolve each projection's physical bindings independently.
                expected = []
                for j in range(count):
                    base = (123456, 654321 + 100000 * j, 111111 + 10000 * j)
                    rows = tails[h] if trim and j % 2 else plan
                    if trim and j == 3:
                        # Core 0 writes the rightmost 512 columns, core 1 the
                        # first 1024. B and Y have different slab strides.
                        a, b, y = base
                        shift = 1 if h < 16 else -1
                        base = a, b + shift * 32768, y + shift * 32
                        rows = (
                            list(cg.program(h, **(opts | dict(direct_cols=512))))
                            if h < 16
                            else plan
                        )
                    expected.extend(
                        tuple(
                            v.addend + base[v.index] if isinstance(v, Address) else v
                            for v in row
                        )
                        for row in rows
                        if not j
                        or (row[0] != 68 and (row[0] != 4 or row[4].index != 0))
                    )
                self.assertEqual(
                    self._stream_packets(actual, compact=compact),
                    self._stream_packets(expected),
                )
                self.assertEqual(actual.count((0xFC0,)), 1)
        for kw in (
            dict(projections=3),
            dict(projections=8, trim_mlp=True),
            dict(projections=4, compact_mlp=True),
            dict(projections=4, trim_mlp=True, compact_mlp=True, rows=16),
            dict(projections=2, trim_mlp=True, compact_mlp=True),
            dict(projections=2, rows=8),
            dict(projections=2, direct_cols=1024),
            dict(projections=2, staged=False),
        ):
            with self.assertRaises(ValueError):
                cg.assemble(2048, resident=True, strided=True, **(opts | kw))

    def test_projection_bytes(self):
        from conversion.projection_bytes import transfers

        mib = 1 << 20
        self.assertEqual(transfers(32, False), (mib // 2, mib // 4))
        self.assertEqual(transfers(512, False), (2 * mib, mib))
        self.assertEqual(transfers(512, True), (mib, mib))
        self.assertEqual(transfers(1024, True), (2 * mib, 2 * mib))
        self.assertEqual(transfers(1536, False), (3 * mib, 3 * mib))
        self.assertEqual(transfers(2048, False), (4 * mib, 4 * mib))
        with self.assertRaises(ValueError):
            transfers(2048, True)

    def test_staged_transfers(self):
        from conversion.xh2_link import link

        for n in (32, 512, 1024, 1536, 2048):
            for rows in (4, 16):
                opts = dict(
                    rows=rows,
                    local_rows=True,
                    trim_rows=True,
                    prepacked=True,
                    direct_cols=n,
                    formatted=True,
                    burst=True,
                )
                for h in range(0, 32, 4):
                    core, tile = h // 16, h // 4 % 4
                    slab = core if n > 1024 else 0
                    span = ((min(n - 1024 * slab, 1024) + 255) // 256) * 65536
                    old = list(cg.program(h, **opts))
                    new = list(cg.program(h, **opts, staged=True))
                    loads = [c for c in new if c[0] == 4 and c[4].index == 1]
                    control = n == 32 and rows == 4
                    receiver = control and tile >= 2
                    self.assertEqual(len(loads), 0 if receiver else 2)
                    if receiver:
                        self.assertNotIn((60, 0x162), new)
                        self.assertNotIn((60, 0x163), new)
                    for half, cmd in enumerate(loads):
                        self.assertEqual((cmd[1] >> 36) + 1, span)
                        self.assertEqual((cmd[3] & 65535) + 1, span // 16)
                        self.assertEqual(
                            cmd[4].addend * 64,
                            (4 * slab + tile) * 524288 + half * 262144,
                        )
                        self.assertEqual(cmd[2], 0xC0000000 + (half << 28))
                        wait = (60, 0x162 + half)
                        self.assertEqual(new.count(wait), 1)
                        self.assertLess(new.index(cmd), new.index(wait))
                        sends = [
                            c
                            for c in new
                            if c[0] == 44 and cmd[2] <= c[2] < cmd[2] + (1 << 28)
                        ]
                        self.assertTrue(sends)
                        for c in sends:
                            size = 2048 if c[1] == 0x400000004201F003 else 6144
                            self.assertLessEqual(((c[2] - cmd[2]) >> 10) + size, span)
                            self.assertLess(new.index(wait), new.index(c))
                    computes = [c for c in old if c[0] == 8]
                    self.assertEqual(
                        computes[::2] if control else computes,
                        [c for c in new if c[0] == 8],
                    )
                    if control:
                        self.assertEqual(new.count((60, 7)), 2)
                        self.assertEqual(
                            [c for c in new if c[0] == 0],
                            [c for c in old if c[0] == 0],
                        )
                        for event in range(0x3B + tile % 2 * 12, 0x47 + tile % 2 * 12):
                            self.assertEqual(new.count((60, event)), 2)
                            self.assertNotIn((60, event + 48), new)

                    def transfers(plan):
                        return [c for c in plan if c[0] == 44 and c[2]]

                    self.assertCountEqual(
                        [] if receiver else transfers(old), transfers(new)
                    )
                    clears = [c for c in old if c[0] == 72]
                    pads = [c for c in old if c[0] == 44 and not c[2]]
                    self.assertEqual(len(clears), 4)
                    self.assertEqual(pads, pads[:2] * 2)
                    self.assertEqual(
                        [c for c in new if c[0] in (44, 72) and not c[2]],
                        [clears[0], *pads[: 1 if control else 2]],
                    )
                    self.assertEqual(new.count((60, 0x37)), 2)
                    self.assertEqual(new.count((60, 0x38)), 0 if control else 1)
                data = product(n, rows // 4, resident=True, strided=True, burst=True)
                self.assertNotEqual(link([data]), link([data], staged=True))
        with self.assertRaises(ValueError):
            list(cg.program(0, staged=True))
        for data in (
            product(512),
            product(257, resident=True, strided=True, burst=True),
        ):
            self.assertEqual(link([data]), link([data], staged=True))

    def test_distribution_batches(self):
        from inference.xh2_te import _prepare, _burst

        for core in (0, 1):
            for tile in range(4):
                for half in (0, 1):
                    for block in range(4):
                        for parity in (0, 1):
                            src = list(
                                _prepare(
                                    core, tile, half, block, parity, formatted=True
                                )
                            )
                            dst = list(_burst(src))
                            if tile // 2 != parity:
                                self.assertEqual(src, dst)
                                continue
                            self.assertEqual(src[:-24], dst[:-24])
                            for i in range(12):
                                self.assertEqual(dst[-24 + i], src[-24 + 2 * i])
                                self.assertEqual(dst[-12 + i], src[-23 + 2 * i])
                                self.assertEqual(
                                    dst[-12 + i], (60, dst[-24 + i][-1] & 255)
                                )
        with self.assertRaises(ValueError):
            list(_burst([(44, 1), (60, 1)] * 12))
        with self.assertRaises(ValueError):
            list(cg.program(0, burst=True))

    def test_options(self):
        with self.assertRaises(ValueError):
            product(2048, strided=True)
        for n in (512, 2048):
            old = product(n, resident=True)
            new = product(n, resident=True, strided=True)
            self.assertEqual(_layout(old), _layout(new))
            self.assertNotEqual(old, new)
