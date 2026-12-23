"""Projected convolutions only replace private, losslessly packable joins."""

import unittest

import numpy as np

from conversion.block import Step
from conversion.graph import Program, plan, _layout
from conversion.qwen35_conv import fuse, packed_weights, projected_conv, SIZES
from conversion.qwen35_layout import product
from conversion.qwen35_prefill import expand
from conversion.qwen35_wide import conv4, join
from conversion.xh2_link import link


def program(*, export=False, shared=False, exact=True):
    parts = tuple(f"qkv.te{i}" for i in range(3))
    steps = [
        Step(product(2048), ("a", f"w{i}"), (part,)) for i, part in enumerate(parts)
    ]
    steps.append(Step(join(SIZES), parts, ("qkv",)))
    conv = conv4()
    steps.append(Step(conv, ("qkv", "w"), ("y", "history")))
    if shared:
        steps.append(Step(conv, ("qkv", "w"), ("other", "history2")))
    weights = {"w": np.full((6144, 4), 1 if exact else 1.3, np.float32)}
    outputs = ("y", "qkv") if export else ("y",)
    return {0: Program(steps, weights, outputs, plan(steps, weights, outputs), {})}


class ProjectedConvTests(unittest.TestCase):
    def test_bits(self):
        raw = np.arange(6144 * 4, dtype=np.uint32).reshape(6144, 4)
        raw[0] = [0x8000, 0x0001, 0x7F7F, 0xFF7F]
        x = (raw << 16).view("f")
        packed = packed_weights(x)
        self.assertEqual(packed.dtype, np.int16)
        self.assertEqual(packed.shape, (1536, 4, 4))
        self.assertTrue(packed.flags.c_contiguous)
        np.testing.assert_array_equal(
            packed.view("u2").swapaxes(1, 2).reshape(raw.shape), raw
        )
        for invalid in [x[:4], x.astype("d"), np.full_like(x, 0.1)]:
            with self.assertRaises(ValueError):
                packed_weights(invalid)

    def test_fusion(self):
        p = program()
        new = fuse(p)
        self.assertIs(fuse(new), new)
        self.assertEqual(len(new[0].steps), 4)
        self.assertEqual(
            new[0].steps[-1],
            Step(projected_conv(), (*p[0].steps[3].inputs, "w"), ("y", "history")),
        )
        self.assertEqual(p[0].constants["w"].dtype, np.float32)
        self.assertEqual(new[0].plan["constant_bytes"], 6144 * 4 * 2)
        self.assertEqual(_layout(projected_conv())[1], _layout(conv4())[1])
        self.assertTrue(link([projected_conv()] * 2))
        for other in (program(export=True), program(shared=True), program(exact=False)):
            self.assertIs(fuse(other), other)

    def test_prefill(self):
        p = fuse(program())[0]
        for k in (4, 8, 16):
            seq = expand(p.steps, k)
            for _ in range(3):
                self.assertIsNone(next(seq)[1])
            for row in range(k):
                opts = dict(row=row, chunk=k)
                data = projected_conv(**opts)
                self.assertEqual(next(seq), (p.steps[-1], row, data))
                self.assertEqual(_layout(data)[0][:3], _layout(join(SIZES, **opts))[0])
        for row in (True, 4, -1):
            with self.assertRaises(ValueError):
                projected_conv(chunk=4, row=row)

    def test_normalized(self):
        from conversion.qwen35_conv import fuse_norm, normalized_conv
        from conversion.qwen35_fused import qkv_norm

        def graph(*, export=False, unit=True, constant=True):
            p = fuse(program())[0]
            outputs = ("q", "k", "v")
            steps = [
                *p.steps,
                Step(qkv_norm(wide=True, unit=unit), ("y", "scale"), outputs),
            ]
            if export:
                outputs += ("y",)
            weights = p.constants.copy()
            if constant:
                weights["scale"] = np.full(128, 128**-0.5, "f")
            return {
                0: Program(steps, weights, outputs, plan(steps, weights, outputs), {})
            }

        p = graph()
        result = fuse_norm(p)
        self.assertIs(fuse_norm(result), result)
        for other in (graph(export=True), graph(unit=False), graph(constant=False)):
            self.assertIs(fuse_norm(other), other)
        q = result[0]
        self.assertEqual(
            q.steps[-1],
            Step(normalized_conv(), p[0].steps[-2].inputs, ("q", "k", "v", "history")),
        )
        self.assertEqual(q.plan["cache"], p[0].plan["cache"])
        self.assertNotIn("scale", q.constants)
        self.assertIn("scale", p[0].constants)
        self.assertTrue(link([normalized_conv()] * 2, indexed=True))
        for k in (4, 8, 16):
            seq = expand(q.steps, k)
            for _ in range(3):
                self.assertIsNone(next(seq)[1])
            for i in range(k):
                self.assertEqual(
                    next(seq), (q.steps[-1], i, normalized_conv(chunk=k, row=i))
                )

    def test_ring_prefill(self):
        from conversion.qwen35_conv import normalized_conv

        for paired in (False, True):
            n = 2 if paired else 3
            steps = program()[0].steps[:n]
            args = tuple(s.outputs[0] for s in steps) + ("weight", "position")
            outputs = ("q", "k", "v", "history")
            s = Step(normalized_conv(paired=paired, ring=True), args, outputs)
            seq = expand([*steps, s], 4)
            for _ in range(n):
                next(seq)
            for row in range(4):
                self.assertEqual(
                    next(seq),
                    (
                        s,
                        row,
                        normalized_conv(paired=paired, ring=True, chunk=4, row=row),
                    ),
                )
            wrong = Step(s.data, args[:-1], outputs)
            with self.assertRaises(ValueError):
                list(expand([*steps, wrong], 4))

    def test_head_partition(self):
        import struct
        from collections import Counter
        from conversion.qwen35_conv import normalized_conv
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED
        from conversion.xh2_link import _section
        from inference.xh2_packet import parameters

        for k, i in [(1, 0), (16, 15)]:
            blob = normalized_conv(chunk=k, row=i)
            inputs, outputs = _layout(blob)
            image = _section(blob)[1].tobytes()
            base = 0x1100000000
            pitch = 1 << 24
            segments = [
                (PARAM, parameters(SCHED, 0x1500000000, IO, 8)),
                (IO, struct.pack("<8Q", *[base + j * pitch for j in range(8)])),
                (BASE, image),
            ]
            writes = Counter()

            def record(addr, n, write):
                j, off = divmod(addr - base, pitch)
                self.assertIn(j, range(8))
                self.assertLessEqual(off + n, (inputs + outputs)[j][1].size)
                if write:
                    self.assertGreaterEqual(j, 4)
                    writes[j, off] += 1
                elif j < 3:
                    self.assertEqual(off // (4 * 4096), i)
                return 0

            for h in range(32):
                list(walk(image, h, segments, access=record))
            expected = Counter(
                (j, off)
                for j, (_, info) in enumerate(outputs, 4)
                for off in range(0, info.size, 8)
            )
            self.assertEqual(writes, expected)

    def test_ring_writes_only_oldest_slot(self):
        import struct
        from collections import Counter
        from conversion.qwen35_conv import normalized_conv
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED
        from conversion.xh2_link import _section
        from inference.xh2_packet import parameters

        base = 0x1100000000
        pitch = 1 << 24
        for paired in (True, False):
            blob = normalized_conv(paired=paired, ring=True)
            ins, outs = _layout(blob)
            self.assertEqual(ins[-1][0], "position")
            image = _section(blob)[1].tobytes()
            count = len(ins) + len(outs)
            segments = [
                (PARAM, parameters(SCHED, 0x1500000000, IO, count)),
                (
                    IO,
                    struct.pack(
                        f"<{count}Q", *[base + j * pitch for j in range(count)]
                    ),
                ),
                (BASE, image),
            ]
            for pos in (0, 127, 254, 255):
                writes = Counter()
                reads = Counter()
                projections = Counter()

                def record(addr, n, write):
                    j, off = divmod(addr - base, pitch)
                    self.assertIn(j, range(count))
                    self.assertLessEqual(off + n, (ins + outs)[j][1].size)
                    if j == len(ins) - 1:
                        self.assertFalse(write)
                        self.assertEqual((off, n), (0, 4))
                        return pos
                    if write:
                        self.assertGreaterEqual(j, len(ins))
                        writes[j, off] += 1
                    elif j == count - 1:
                        reads[off] += 1
                    elif ins[j][0].startswith("y") or ins[j][0] == "w":
                        projections[j, off, n] += 1
                    return 0

                for h in range(32):
                    list(walk(image, h, segments, access=record))
                self.assertEqual(reads, Counter(range(0, 6144 * 12, 8)))
                # Prefetch must stop before the head / tensor boundary. The
                # second paired product contains V followed by the unused gate.
                self.assertEqual(
                    projections,
                    Counter(
                        (j, off, 8)
                        for j, (name, info) in enumerate(ins[:-1])
                        for off in range(
                            0, info.size // (2 if paired and name == "y1" else 1), 8
                        )
                    ),
                )
                expected = Counter(
                    (j, off)
                    for j, (_, info) in enumerate(outs, len(ins))
                    for off in range(0, info.size, 8)
                    if j != count - 1 or off // 16 % 3 == pos % 3
                )
                self.assertEqual(writes, expected)

    def test_vp_queries(self):
        import struct
        from conversion.qwen35_conv import normalized_conv
        from conversion.qwen35_vp import workspace
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED
        from conversion.xh2_link import _section
        from inference.xh2_packet import parameters

        work = 0x1500000000
        data = normalized_conv(ring=True, packed_qk=True)
        image = _section(data)[1].tobytes()
        pointers = [0x1100000000 + (j << 24) for j in range(9)]
        segments = [
            (PARAM, parameters(SCHED, work, IO, 9)),
            (IO, struct.pack("<9Q", *pointers)),
            (BASE, image),
        ]
        for hart in range(32):
            stores = []

            def record(addr, n, write):
                if addr >= work:
                    self.assertTrue(write)
                    stores.append((addr - work, n))
                return 0

            list(walk(image, hart, segments, access=record))
            offset = (hart % 16) * (workspace(256) // 16) + (256 if hart < 16 else 0)
            self.assertEqual(stores, [(offset + 8 * i, 8) for i in range(32)])

    def test_query_pair_requires_matching_dataflow(self):
        from conversion.qwen35_conv import normalized_conv
        from conversion.qwen35_greedy import pack_queries, _vp_history
        from conversion.qwen35_controls import controls
        from conversion.qwen35_layout import product
        from dataclasses import replace

        conv = normalized_conv(ring=True)
        ab = product(32, resident=True, strided=True, burst=True)
        steps = [
            Step(conv, (), ("q", "k", "v", "state")),
            Step(ab, (), ()),
            Step(controls(), (), ()),
            Step(_vp_history(False), ("q", "k", "v"), ()),
        ]
        original = [s.data for s in steps]
        for i in range(4):
            bad = original.copy()
            bad[i] = b"other"
            before = bad.copy()
            self.assertEqual(pack_queries(steps, bad), 0)
            self.assertEqual(bad, before)
        blobs = original.copy()
        wrong = replace(steps[-1], inputs=("k", "q", "v"))
        self.assertEqual(pack_queries([*steps[:-1], wrong], blobs), 0)
        self.assertEqual(blobs, original)
        self.assertEqual(pack_queries(steps, blobs), 1)
        self.assertEqual(
            blobs,
            [
                normalized_conv(ring=True, packed_qk=True),
                ab,
                controls(),
                _vp_history(True),
            ],
        )
        self.assertEqual([s.data for s in steps], original)
