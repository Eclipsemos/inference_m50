import unittest
from dataclasses import replace

import numpy as np

from conversion.block import Step
from conversion.graph import Program, plan
from conversion.qwen35_conv import projected_conv
from conversion.qwen35_gate import gate_pack
from conversion.qwen35_layout import product
from conversion.qwen35_paired_qkv import LAYERS, NAMES, upgrade, prepare
from conversion.qwen35_prefill import expand


def fixture():
    steps = []
    tile = np.zeros((2, 4, 2048, 4, 64), dtype="i1")
    weights = {}
    packed = {}
    data = product(2048, resident=True, strided=True, burst=True)
    for i in LAYERS:
        prefix = f"layers.{i}."
        names = [prefix + k for k in NAMES]
        outputs = [k.replace(".b", ".te") for k in names]
        for k, out in zip(names, outputs):
            steps.append(Step(data, (prefix + "qkv.a0", k), (out,)))
            weights[k] = tile
        for k in names[::2]:
            packed[k] = tile
        steps.append(
            Step(
                projected_conv(),
                (*outputs[:3], prefix + "conv"),
                (prefix + "conv_silu", prefix + "history"),
            )
        )
        steps.append(
            Step(
                gate_pack("swiglu"),
                (outputs[3], prefix + "norm"),
                (prefix + "attn.a0", prefix + "attn.a1024"),
            )
        )
    out = steps[-1].outputs
    return Program(steps, weights, out, plan(steps, weights, out), {}), packed


class PairedQKVTest(unittest.TestCase):
    def test_fuse_and_prefill(self):
        p, packed = fixture()
        result = upgrade({0: p}, packed)[0]
        self.assertEqual(len(result.steps), len(p.steps) - 36)
        self.assertEqual(result.plan["cache"], p.plan["cache"])
        self.assertEqual(len(p.constants), 72)
        self.assertEqual(len(result.constants), 36)
        first, second, conv, gate = result.steps[:4]
        self.assertEqual(conv.inputs[:2], (*first.outputs, *second.outputs))
        self.assertEqual(gate.inputs[0], second.outputs[0])
        for chunk in (4, 8, 16):
            it = expand(result.steps, chunk)
            next(it)
            next(it)
            for builder in (projected_conv, lambda **kw: gate_pack("swiglu", **kw)):
                for row in range(chunk):
                    self.assertEqual(
                        next(it)[2], builder(paired=True, row=row, chunk=chunk)
                    )

    def test_select_layers(self):
        p, packed = fixture()
        values = {k: v for k, v in packed.items() if k.startswith("layers.9.")}
        selected = dict(values, layers=np.array([9], np.int32))
        result = upgrade({0: p}, selected)[0]
        self.assertEqual(len(p.steps) - len(result.steps), 2)
        i = 6 * LAYERS.index(9)
        self.assertEqual(result.steps[:i], p.steps[:i])
        self.assertEqual(result.steps[i + 4 :], p.steps[i + 6 :])
        self.assertEqual(result.steps[i + 2].data, projected_conv(paired=True))
        self.assertEqual(result.steps[i + 3].data, gate_pack("swiglu", paired=True))
        self.assertEqual(
            p.plan["constant_bytes"] - result.plan["constant_bytes"], 8 << 20
        )
        self.assertEqual(result.plan["feeds"], p.plan["feeds"])
        for marker in ([], [True], [3], [9, 9], [9, 10], [12], [[9]]):
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                upgrade({0: p}, dict(values, layers=np.array(marker, np.int32)))
        for bad in (
            values,
            dict(values, layers=np.array([9.0])),
            dict(packed, layers=selected["layers"]),
        ):
            with self.assertRaises(ValueError):
                upgrade({0: p}, bad)
        for invalid in ((), (3,), (2, 2), (True,)):
            with self.assertRaises(ValueError):
                next(prepare(p, np.ones((1, 18, 1024), "f"), layers=invalid))

    def test_reject_unpaired_inputs(self):
        p, packed = fixture()
        with self.assertRaises(ValueError):
            upgrade({0: p}, {})
        with self.assertRaises(ValueError):
            upgrade({0: replace(p, steps=p.steps[:-1])}, packed)
        with self.assertRaises(ValueError):
            upgrade({0: replace(p, outputs=p.steps[0].outputs)}, packed)
        with self.assertRaises(ValueError):
            next(prepare(p, np.zeros((1, 24, 1024), "f")))
        with self.assertRaises(ValueError):
            gate_pack("sigmoid_mul", paired=True)
        packed[next(iter(packed))] = np.zeros(1)
        with self.assertRaises(ValueError):
            upgrade({0: p}, packed)

    def test_paired_normalization(self):
        from conversion.qwen35_conv import fuse_norm, normalized_conv
        from conversion.qwen35_fused import qkv_norm, rms
        from conversion.qwen35_gate import fuse_norm as fuse_gate, normalized_gate

        p, packed = fixture()
        first, second, conv, gate = upgrade({0: p}, packed)[0].steps[:4]
        w = {"unit": np.full(128, 128**-0.5, "f")}
        for combine in (False, True):
            outputs = gate.outputs[:1] if combine else gate.outputs
            steps = [
                first,
                second,
                conv,
                Step(
                    qkv_norm(wide=True, unit=True),
                    (conv.outputs[0], "unit"),
                    ("q", "k", "v"),
                ),
                Step(
                    rms((16, 128), paired=True, wide=True),
                    ("x", "weight"),
                    gate.inputs[1:],
                ),
                Step(
                    gate_pack("swiglu", paired=True, combine=combine),
                    gate.inputs,
                    outputs,
                ),
            ]
            graph = {0: Program(steps, w, outputs, plan(steps, w, outputs), {})}
            result = fuse_gate(fuse_norm(graph))[0]
            self.assertEqual(len(result.steps), 4)
            self.assertEqual(result.plan["cache"], graph[0].plan["cache"])
            self.assertEqual(result.steps[-1].inputs, (*second.outputs, "x", "weight"))
            for k in (4, 8, 16):
                it = expand(result.steps, k)
                next(it)
                next(it)
                for row in range(k):
                    self.assertEqual(
                        next(it)[2], normalized_conv(paired=True, row=row, chunk=k)
                    )
                for row in range(k):
                    self.assertEqual(
                        next(it)[2],
                        normalized_gate(paired=True, combine=combine, row=row, chunk=k),
                    )
