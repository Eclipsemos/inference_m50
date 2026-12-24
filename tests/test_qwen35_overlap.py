"""Check worker register ownership, stripe coverage and lane signals offline."""

import unittest
from types import SimpleNamespace
from conversion.qwen35_overlap import workers, top, SIZES, schedule
from conversion.xh2_link import _split_code, link
from conversion.qwen35_layout import product
from inference.xh2_te_codegen import decode, _issue, program
from inference.xh2_te import _barrier


class OverlapTests(unittest.TestCase):
    def test_projection_workers(self):
        d = product(2048, resident=True, strided=True, burst=True)
        for paired in (True, False):
            wk = workers(16384, paired)
            self.assertTrue(all((w & 127) not in (0x73, 0x7B, 0x6F, 0x67) for w in wk))
            self.assertTrue(
                all(
                    (w & 127) in (0x23, 0x63, 0x07, 0x27)
                    or w >> 7 & 31 not in range(1, 6)
                    for w in wk
                )
            )
            for n in (4, 8):
                c = _split_code(
                    d, split=False, staged=True, projections=n, worker=wk
                ).tolist()
                sync = list(_issue(_barrier(), {}))
                stripes = []
                for h in range(32):
                    if h % 4 == 0:
                        continue
                    p = c.index((h << 20) | 0x313)
                    pc = p + 2 + decode(c[p + 2]).imm // 4
                    self.assertTrue(c[pc : pc + len(sync)] == sync)
                    pc += len(sync)
                    op = decode(c[pc])
                    self.assertTrue(op.op == "addi" and op.rd == 4 and op.rs1 == 0)
                    self.assertEqual(op.imm, h - 1)
                    start = 256 * (op.imm // 4) + 84 * (op.imm % 4)
                    stripes.extend(range(start, start + 88))
                    pc += 1
                    dest = pc + decode(c[pc]).imm // 4
                    self.assertTrue(c[dest : dest + len(wk) + 1] == [*wk, 0x8067])
                    pc += 1
                    self.assertTrue(c[pc : pc + len(sync)] == sync)
                    pc += len(sync) + 2
                    val = decode(c[pc]).imm + decode(c[pc + 1]).imm
                    plan = list(
                        program(
                            h,
                            rows=4,
                            local_rows=True,
                            trim_rows=True,
                            prepacked=True,
                            direct_cols=2048,
                            formatted=True,
                            burst=True,
                            staged=True,
                        )
                    )
                    self.assertTrue(val == plan[8][1])
                    end = list(_issue(plan[8:], {}, {val: 20}))
                    self.assertTrue(c[pc + 2 : pc + 2 + len(end)] == end)
                self.assertEqual(set(stripes), set(range(2048)))
                data = link(
                    [top(SIZES, 16384, paired=paired), *[d] * n],
                    staged=True,
                    streams={1: n},
                    indexed=True,
                    workers={1: wk},
                )
                self.assertTrue(data)

    def test_repeated_paired_workers(self):
        import struct
        from conversion.trace_matmul import BASE, PARAM, SCHED, IO, RELOCATED, walk
        from conversion.qwen35_overlap import paired_offsets, relative_worker
        from inference.xh2_packet import parameters

        self.assertEqual(len(paired_offsets()), 15)
        self.assertNotIn(workers(16384, False), paired_offsets())
        self.assertNotIn(workers(1, True), paired_offsets())
        self.assertTrue(all(decode(w).rd not in (2, 17) for w in relative_worker()))
        d = product(2048, resident=True, strided=True, burst=True)
        table = IO + 4096
        for n in (4, 8):
            blobs, descriptors = [], []
            streams, jobs = {}, {}
            for i, start in enumerate((0, 16384, 229376)):
                blobs.append(top(SIZES, start, paired=True))
                jobs[len(blobs)] = workers(start, True)
                streams[len(blobs)] = n
                base = 0x1400000000 + i * 0x1000000
                descriptors.append(
                    struct.pack("<5Q", *(base + 0x20000 * j for j in range(5)))
                )
                blobs.extend([d] * n)
                for j in range(n):
                    offset = 0x1000000 * (n * i + j)
                    descriptors.append(
                        struct.pack("<3Q", *(r + offset for r in RELOCATED[:3]))
                    )
            options = dict(streams=streams, workers=jobs, indexed=True, staged=True)
            self.assertEqual(
                link(blobs, **options), link(blobs, share_selection=True, **options)
            )
            old, new = [
                link(blobs, reuse=True, share_selection=flag, **options)
                for flag in (False, True)
            ]
            self.assertLess(len(new), len(old))
            segments = [
                (PARAM, parameters(SCHED, RELOCATED[3], IO, len(blobs))),
                (
                    IO,
                    b"".join(
                        struct.pack("<Q", table + 64 * j) for j in range(len(blobs))
                    ),
                ),
                *((table + 64 * j, desc) for j, desc in enumerate(descriptors)),
            ]

            def trace(image, hart):
                visits = []

                def record(addr, size, write):
                    visits.append((addr, size, write))
                    return 0

                cmds = [
                    r[1:]
                    for r in walk(
                        image, hart, [*segments, (BASE, image)], access=record
                    )
                ]
                return cmds, visits

            for h in range(32):
                self.assertEqual(trace(old, h), trace(new, h))

    def test_alias(self):
        def mod(a, b):
            def tensor(addr):
                return SimpleNamespace(
                    buffer=lambda: SimpleNamespace(ipu=addr),
                    info=SimpleNamespace(size=64),
                )

            return SimpleNamespace(
                inputs=["x"],
                outputs=["y"],
                get_dev_input=lambda _: tensor(a),
                get_dev_output=lambda _: tensor(b),
            )

        previous = mod(512, 768)
        previous._previous_top = (0, True)
        blobs = [top(SIZES, 0, paired=True), *([b"te"] * 4)]
        mods = [previous, *[mod(0, 64 * i) for i in range(1, 5)]]
        self.assertEqual(schedule(blobs, mods, {1: 4}), {1: workers(0, True)})
        for bad in (mod(0, 481), mod(790, 64)):
            self.assertFalse(schedule(blobs, [*mods[:-1], bad], {1: 4}))
        with self.assertRaises(ValueError):
            schedule([b"wrong", *blobs[1:]], mods, {1: 4})
