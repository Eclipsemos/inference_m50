"""Verify device greedy selection only accepts a complete, ordered head."""

from dataclasses import replace
import unittest
import numpy as np
from conversion.qwen35_head import paired_weight, paired_join, paired_shards, SIZES
from conversion.qwen35_layout import format_weight
from conversion.prepack_te import pack_weight, direct_weight
from conversion.block import Step
from conversion.graph import _layout
from conversion.qwen35_wide import join
from conversion.qwen35_te import concatenate
from conversion.qwen35_greedy import top, select, shards
from conversion.xh2_link import link


class GreedyTests(unittest.TestCase):
    def test_compact_head(self):
        for compact, count in ((False, 94), (True, 78)):
            paired = paired_shards(compact)
            self.assertEqual(tuple(sorted(set(paired))), paired)
            self.assertTrue(set(paired) <= set(range(15)))
            self.assertEqual(122 - 4 * len(paired), count)
        self.assertEqual(
            set(paired_shards(True)) - set(paired_shards(False)), {1, 2, 3, 4}
        )

    def test_select_stripes(self):
        import struct
        from conversion.trace_matmul import BASE, IO, PARAM, RELOCATED, SCHED, walk
        from conversion.xh2_link import _section
        from inference.xh2_packet import parameters

        # Trace the real integer comparisons. Replace the final store with
        # a trace event carrying the same pointer and token register.
        rng = np.random.default_rng(296)
        for groups in (1, 3, 16):
            words = _section(select(groups))[1].copy()
            self.assertEqual(words[-3] & 0x707F, 0x2023)
            words[-3] = (int(words[-3]) & 0x1FF8000) | 0x307B
            image = words.tobytes()
            src, dst = RELOCATED[:2]
            segments = [
                (PARAM, parameters(SCHED, 0, IO, 2)),
                (IO, struct.pack("<QQ", src, dst)),
                (BASE, image),
            ]
            for score in (-2139095039, -1, 0, 2139095039, 2139095040):
                pairs = np.empty((32 * groups, 2), dtype="<i4")
                pairs[:, 0] = max(-2139095039, score - 1)
                pairs[:, 1] = rng.permutation(len(pairs)) + 246000
                pairs[[0, -1], 0] = score
                pairs[-1, 1] = 73
                events = list(walk(image, 0, [*segments, (src, pairs.tobytes())]))
                self.assertEqual(
                    [(x, y & 0xFFFFFFFF) for _, op, x, y in events if op == 0],
                    [(dst, 0xFFFFFFFF if score == 2139095040 else 73)],
                )

    def test_layout(self):
        for sizes, start in [((2048,) * 8, 0), ((2048, 512), 245760)]:
            data = top(sizes, start)
            ins, outs = _layout(data)
            self.assertEqual(ins, _layout(join(sizes))[0])
            self.assertEqual(outs[0][1].shape, (32, 2))
            self.assertEqual(_layout(select(16))[1][0][1].size, 4)
            self.assertTrue(link([data, select(1)]))
        for sizes, start in [
            ((), 0),
            ((2048,) * 9, 0),
            ((127,), 0),
            ((512,), -1),
            ((512,), 248000),
        ]:
            with self.assertRaises(ValueError):
                top(sizes, start)
        for n in (True, 0, 17):
            with self.assertRaises(ValueError):
                select(n)

    def test_paired_layout(self):
        data = top(SIZES, 131072, paired=True)
        ins, outs = _layout(paired_join())
        self.assertEqual(ins, _layout(data)[0])
        self.assertEqual(len(ins), 4)
        self.assertEqual(outs[0][1].shape, (1, 16384))
        self.assertTrue(link([paired_join(), data, select(1)]))
        with self.assertRaises(ValueError):
            top((2048, 512), 245760, paired=True)

    def test_weight_order(self):
        w = np.zeros((4096, 1024), np.float32)
        w[19, 64] = 1
        w[2048 + 7, 63] = -2
        w[-1, -1] = 3
        bits = (w.view(np.int32) >> 16).astype(np.int16)
        expected = np.zeros((1, 2048, 2048), np.float16)
        expected[0, 64, 19] = 1
        expected[0, 1024 + 63, 7] = -2
        expected[0, -1, -1] = 3
        np.testing.assert_array_equal(
            paired_weight(bits),
            format_weight(direct_weight(pack_weight(expected), 2048), 2048),
        )
        for bad in (bits[:-1], w):
            with self.assertRaises(ValueError):
                paired_weight(bad)

    def test_order(self):
        steps = []
        for i in range(16):
            sizes = (2048,) * 8 if i < 15 else (2048, 512)
            steps.append(
                Step(
                    join(sizes),
                    tuple(f"x{i}_{j}" for j in range(len(sizes))),
                    (f"logits.y{i}",),
                )
            )
        for i, names, sizes in [
            ("logits.join0", tuple(f"logits.y{i}" for i in range(10)), (16384,) * 10),
            (
                "logits.join1",
                tuple(f"logits.y{i}" for i in range(10, 16)),
                (16384,) * 5 + (2560,),
            ),
            ("logits", ("logits.join0", "logits.join1"), (163840, 84480)),
        ]:
            steps.append(Step(concatenate(sizes), names, (i,)))
        self.assertEqual(len(shards(steps)), 16)
        steps[8] = replace(steps[8], data=paired_join(), inputs=steps[8].inputs[::2])
        self.assertEqual(shards(steps)[8][2], SIZES)
        with self.assertRaises(ValueError):
            shards(steps[:-1])
        with self.assertRaises(ValueError):
            shards([*steps[:-1], replace(steps[-1], inputs=steps[-1].inputs[::-1])])
        with self.assertRaises(ValueError):
            shards([steps[1], steps[0], *steps[2:]])
