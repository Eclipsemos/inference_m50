"""Projecting QKV may overlap historical taps only for disjoint bindings."""

from collections import Counter
import struct
from types import SimpleNamespace
import unittest

from conversion.qwen35_conv import normalized_conv
from conversion.qwen35_layout import product
from conversion.qwen35_overlap import history_streams, schedule_history
from conversion.qwen35_vp import workspace
from conversion.qwen35_controls import controls
from conversion import qwen35_greedy as gr, xh2_link as lk
from conversion.trace_matmul import BASE, IO, PARAM, SCHED, walk
from inference.xh2_packet import parameters


def addr(j):
    return 0x1100000000 + 0x1000000 * j


def group():
    orig = normalized_conv(
        ring=True, folded=True, local_v=True, local_k=True, packed_qk=True
    )
    return [product(2048, resident=True, strided=True, burst=True)] * 4 + [
        orig,
        product(32, resident=True, strided=True, burst=True),
        controls(folded=True),
        gr._vp_history(True, local_v=True, local_k=True),
    ]


class HistoryTests(unittest.TestCase):
    def test_aliases(self):
        def tensor(a):
            return SimpleNamespace(
                buffer=lambda: SimpleNamespace(ipu=a), info=SimpleNamespace(size=16)
            )

        def output(a):
            return SimpleNamespace(get_dev_output=lambda name: tensor(a))

        reads = dict(w=addr(8), position=addr(9))
        conv = output(addr(10))
        conv.get_dev_input = lambda key: tensor(reads[key])
        mods = [output(addr(i)) for i in range(4)] + [conv]
        size = workspace(256)
        self.assertEqual(history_streams(mods, {0: 4}, [4], size), {0})
        self.assertFalse(history_streams(mods, {0: 4}, [4], size - 1))
        self.assertFalse(history_streams(mods, {0: 2}, [4], size))
        for a in [*reads.values(), addr(10)]:
            for i in range(4):
                with self.subTest(read=a, projection=i):
                    mods[i] = output(a + 8)
                    self.assertFalse(history_streams(mods, {0: 4}, [4], size))
                    mods[i] = output(addr(i))

    def test_fallback(self):
        seq = group()
        with self.assertRaises(ValueError):
            normalized_conv(ring=True, precomputed=True)
        for candidates, dots, workers, trimmed in [
            (set(), {5}, {}, ()),
            ({0}, set(), {}, ()),
            ({0}, {5}, {0: ()}, ()),
            ({0}, {5}, {}, {0}),
        ]:
            self.assertEqual(
                schedule_history(seq, {0: 4}, candidates, dots, workers, trimmed),
                (seq, set()),
            )
        seq[4] = normalized_conv(ring=True)
        self.assertEqual(schedule_history(seq, {0: 4}, {0}, {5}, {}, ()), (seq, set()))

    def test_precompute(self):
        seq = group()
        tables = [(20, 21 + j, j if j < 3 else 25) for j in range(4)] + [
            tuple(range(9)),
            (9, 10, 11),
            (11, 12, 13, 14, 15),
            (5, 6, 7, 14, 15, 4, 16, 17),
        ]
        base = 0x1500000000
        tab = IO + 4096
        kw = dict(
            staged=True,
            early_dot=True,
            stagger=True,
            reuse=True,
            indexed=True,
            streams={0: 4},
        )
        images = [lk.link(seq, **kw, history_candidates=x) for x in [(), (0,)]]
        self.assertNotEqual(*images)
        delta = Counter(
            (base + 1024 + j, 8, write)
            for j in range(0, 6144, 8)
            for write in (True, False)
        )
        delta[addr(4), 4, False] = 24

        def trace(image, pos):
            seg = [
                (PARAM, parameters(SCHED, base, IO, len(seq))),
                (BASE, image),
                (
                    IO,
                    lk._staggered_table(
                        [SimpleNamespace(ipu=tab + 1024 * j) for j in range(len(seq))]
                    ).tobytes(),
                ),
                *(
                    (tab + 1024 * j, struct.pack(f"<{len(z)}Q", *map(addr, z)))
                    for j, z in enumerate(tables)
                ),
            ]
            visits = Counter()
            events = []

            def record(a, n, write):
                visits[a, n, write] += 1
                if base + 1024 <= a < base + 7168 and (write or n == 8):
                    off = a - base - 1024
                    self.assertEqual(off // 768, h // 4)
                    self.assertEqual(h % 4, 1 + off % 768 // 256 if write else 0)
                return pos if a == addr(4) else 0

            for h in range(32):
                events.append(
                    [(k, x, y) for _, k, x, y in walk(image, h, seg, access=record)]
                )
            return visits, events

        for pos in range(3):
            baseline, before = trace(images[0], pos)
            actual, after = trace(images[1], pos)
            self.assertEqual(before, after)
            self.assertEqual(baseline + delta, actual)
