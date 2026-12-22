"""Verify device greedy selection only accepts a complete, ordered head."""

from dataclasses import replace
import unittest
from conversion.block import Step
from conversion.graph import _layout
from conversion.qwen35_wide import join
from conversion.qwen35_te import concatenate
from conversion.qwen35_greedy import top, select, shards
from conversion.xh2_link import link


class GreedyTests(unittest.TestCase):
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
        with self.assertRaises(ValueError):
            shards(steps[:-1])
        with self.assertRaises(ValueError):
            shards([*steps[:-1], replace(steps[-1], inputs=steps[-1].inputs[::-1])])
        with self.assertRaises(ValueError):
            shards([steps[1], steps[0], *steps[2:]])
