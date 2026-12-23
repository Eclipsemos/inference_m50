import unittest
from dataclasses import replace
from pathlib import Path
import json

import numpy as np

from conversion.block import Step
from conversion.graph import Program, plan
from conversion.qwen35_combined import upgrade, prepare, selected_keys
from conversion.qwen35_gate import gate_pack
from conversion.qwen35_layout import product
from conversion.qwen35_mlp import mlp_pack
from conversion.qwen35_prefill import expand
from conversion.qwen35_wide import tile


def fixture():
    steps = []
    slab = np.zeros((1, 4, 2048, 4, 64), dtype="i1")
    weights = {}
    packed = {}
    code = product(1024, resident=True, strided=True, burst=True)
    for i in range(24):
        for op, count in (("attn", 2), ("down", 4)):
            prefix = f"layers.{i}.{op}."
            acts = tuple(prefix + f"a{1024 * j}" for j in range(count))
            outputs = tuple(prefix + f"te0_{1024 * j}" for j in range(count))
            if count == 2:
                steps.append(
                    Step(
                        gate_pack("sigmoid_mul"), (prefix + "x", prefix + "gate"), acts
                    )
                )
            else:
                steps.append(
                    Step(mlp_pack(paired=True), (prefix + "gate", prefix + "up"), acts)
                )
            for j in range(count):
                key = prefix + f"b0_{1024 * j}"
                weights[key] = slab
                if j % 2 == 0:
                    packed[key] = slab
                steps.append(Step(code, (acts[j], key), (outputs[j],)))
            steps.append(
                Step(
                    tile(1024, count, residual=True, sums=True),
                    (*outputs, prefix + "residual"),
                    (prefix + "out", prefix + "sums"),
                )
            )
    out = steps[-1].outputs
    return Program(steps, weights, out, plan(steps, weights, out), {}), packed


class CombinedTest(unittest.TestCase):
    def test_projection_pairs(self):
        p, packed = fixture()
        result = upgrade({0: p}, packed)[0]
        self.assertEqual(len(p.steps) - len(result.steps), 72)
        self.assertEqual(
            p.plan["constant_bytes"] - result.plan["constant_bytes"], 144 << 20
        )
        self.assertEqual(result.plan["feeds"], p.plan["feeds"])
        self.assertEqual(len(p.constants), 144)
        gate, attention, residual, mlp, a, b, down = result.steps[:7]
        self.assertEqual(gate.outputs, attention.inputs[:1])
        self.assertEqual(attention.outputs, residual.inputs[:-1])
        self.assertEqual(mlp.outputs, (a.inputs[0], b.inputs[0]))
        self.assertEqual((*a.outputs, *b.outputs), down.inputs[:-1])
        for chunk in (4, 8, 16):
            seq = expand(result.steps[:3], chunk)
            for row in range(chunk):
                self.assertEqual(
                    next(seq)[2],
                    gate_pack("sigmoid_mul", combine=True, chunk=chunk, row=row),
                )
            next(seq)
            for row in range(chunk):
                self.assertEqual(
                    next(seq)[2],
                    tile(
                        1024,
                        1,
                        residual=True,
                        sums=True,
                        combine=True,
                        chunk=chunk,
                        row=row,
                    ),
                )

    def test_split_attention(self):
        from conversion.graph import _layout
        from conversion.qwen35_combined import split_attention, split_product
        from inference.xh2_te import program

        p, packed = fixture()
        q = upgrade({0: p}, packed)[0]
        changes = split_attention(q)
        self.assertEqual(len(changes), 48)
        for i in range(0, len(q.steps), 7):
            self.assertEqual(changes[i + 1], split_product())
            for j in (i + 1, i + 2):
                self.assertNotEqual(q.steps[j].data, changes[j])
                self.assertEqual(_layout(q.steps[j].data), _layout(changes[j]))
        # A shared or externally visible product must retain contiguous columns.
        visible = replace(q, outputs=q.steps[1].outputs)
        self.assertNotIn(1, split_attention(visible))
        shared = replace(q, steps=[*q.steps, q.steps[2]])
        self.assertNotIn(1, split_attention(shared))
        self.assertFalse(split_attention(p))
        with self.assertRaises(ValueError):
            tile(1024, 2, combine=True, residual=True, split_columns=True)
        opts = dict(
            rows=4,
            local_rows=True,
            prepacked=True,
            trim_rows=True,
            direct_cols=1024,
            formatted=True,
            burst=True,
            staged=True,
            split_columns=True,
        )
        for bad in (
            dict(rows=16),
            dict(direct_cols=512),
            dict(split_cores=True),
            dict(staged=False),
        ):
            with self.assertRaises(ValueError):
                list(program(0, **(opts | bad)))
        ranges = []
        for hart in range(0, 32, 4):
            rows = list(program(hart, **opts))
            self.assertEqual(sum(r[0] == 8 for r in rows), 8)
            for r in rows:
                if r[0] == 4 and r[4].index == 1:
                    ranges.append((r[4].addend * 64, (r[1] >> 36) + 1))
        self.assertEqual(sorted(ranges), [(i * 131072, 131072) for i in range(16)])

    def test_select_family(self):
        p, packed = fixture()
        for family, tiles in (("attention", 24), ("down", 48), ("all", 72)):
            subset = {k: packed[k] for k in selected_keys(family)}
            q = upgrade({0: p}, subset)[0]
            self.assertEqual(len(p.steps) - len(q.steps), tiles)
            self.assertEqual(len(p.constants) - len(q.constants), tiles)
            self.assertEqual(p.plan["feeds"], q.plan["feeds"])
            self.assertEqual(p.outputs, q.outputs)
            subset.pop(next(iter(subset)))
            with self.assertRaises(ValueError):
                upgrade({0: p}, subset)
        with self.assertRaises(ValueError):
            selected_keys("unknown")

    def test_reject_invalid(self):
        p, packed = fixture()
        with self.assertRaises(ValueError):
            upgrade({0: p}, {})
        with self.assertRaises(ValueError):
            upgrade({0: replace(p, steps=p.steps[:-1])}, packed)
        with self.assertRaises(ValueError):
            upgrade({0: replace(p, outputs=p.steps[1].outputs)}, packed)
        with self.assertRaises(ValueError):
            tile(1024, 4, combine=True, residual=True)
        with self.assertRaises(ValueError):
            next(prepare(p, np.empty((1, 24, 1024), "f")))

    def test_device_kernels(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m189/kernels.jsonl"
        )
        report = json.loads(path.read_text())
        self.assertEqual(report["free_before"], report["free_after"])
        self.assertEqual(len(report["tests"]), 90)
        self.assertTrue(all(t["bitwise"] and t["guards"] for t in report["tests"]))
