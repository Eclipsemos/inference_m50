import unittest
from unittest.mock import patch

import numpy as np

from conversion.block import Step
from conversion.graph import Program, plan
from conversion.qwen35_gptq_head import prepare, upgrade, SHARDS
from conversion.qwen35_head import paired_join, SIZES
from conversion.qwen35_layout import product
from conversion.qwen35_te import concatenate, reduce_join


class VocabularyTest(unittest.TestCase):
    def test_subset(self):
        steps = []
        weights = {}
        tile = np.zeros((2, 4, 2048, 4, 64), "i1")
        calibrated = np.ones_like(tile)
        paired = {}
        for i in range(8):
            name = f"logits.te{2048 * i}_0"
            key = f"logits.b{2048 * i}_0"
            steps.append(Step(product(2048), ("logits.a0", key), (name,)))
            weights[key] = tile
            if not i % 2:
                paired[key] = calibrated
        names = tuple(s.outputs[0] for s in steps)
        steps += [
            Step(reduce_join(SIZES, chunk=1), names, ("logits.y14336",)),
            Step(concatenate((16384, 32)), ("logits.y14336", "other"), ("logits",)),
        ]
        outputs = ("logits",)
        p = Program(steps, weights, outputs, plan(steps, weights, outputs), {})
        q = upgrade({0: p}, paired, shards=(0,))[0]
        self.assertEqual(q.steps[:-2], steps[:8:2])
        self.assertEqual(
            q.steps[-2], Step(paired_join(), names[::2], ("logits.y14336",))
        )
        self.assertEqual(q.steps[-1], steps[-1])
        self.assertEqual(set(q.constants), set(paired))
        self.assertTrue(all(v is calibrated for v in q.constants.values()))
        self.assertEqual(len(p.constants), 8)
        for subset in ((), (0, 0), (True,), (15,), (1,)):
            with self.assertRaises(ValueError):
                upgrade({0: p}, paired, shards=subset)
        for bad in ({}, {"logits.b0_0": tile[0]}):
            with self.assertRaises(ValueError):
                upgrade({0: p}, bad, shards=(0,))

    def test_prepare(self):
        self.assertEqual(SHARDS, (0, 5, 6, 7))
        table = np.broadcast_to(np.int16(0), (248320, 1024))
        with (
            patch(
                "conversion.qwen35_gptq_head.quant", return_value=np.zeros((4096, 1))
            ) as quant,
            patch("conversion.qwen35_gptq_head.pack", return_value=None),
        ):
            keys = list(dict(prepare(table, np.ones((1, 1024), "f"), shards=(7,))))
        self.assertEqual(keys, [f"logits.b{114688 + i * 4096}_0" for i in range(4)])
        self.assertEqual(quant.call_count, 4)
