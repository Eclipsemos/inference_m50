import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from conversion.block import Step
from conversion.compile_graph import save, load
from conversion.graph import Program, plan, _layout
from conversion.qwen35_te import matmul, CHUNKS
from conversion.qwen35_prepack import prepack, product
from conversion.qwen35_prefill import expand


class PrepackTests(unittest.TestCase):
    def test_roundtrip(self):
        steps = [
            Step(matmul(1536, narrow=True), (name, "b"), (name + ".te0_0",))
            for name in ("x", "y")
        ]
        outputs = tuple(s.outputs[0] for s in steps)
        weights = {"b": np.ones((1, 2048, 1536), np.float16)}
        p = Program(
            steps,
            weights,
            outputs,
            plan(steps, weights, outputs, separate_tiles=True),
            {},
        )
        graph = prepack({0: p})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.xh2"
            save(graph, path)
            new = load(path)[0]
        self.assertEqual(p.constants["b"].dtype, np.float16)
        self.assertEqual(new.plan["constant_bytes"], 4194304)
        self.assertTrue(new.plan["separate_tiles"])
        self.assertEqual(new.plan["allocation"], p.plan["allocation"])
        np.testing.assert_array_equal(new.constants["b"], graph[0].constants["b"])
        for s in new.steps:
            self.assertEqual(s.data, product(1536))
        for chunk in CHUNKS:
            _, lane, data = next(expand(new.steps, chunk))
            self.assertIsNone(lane)
            ins, outs = _layout(data)
            self.assertEqual(outs[0][1].shape, (1, 4 * chunk, 1536))
            self.assertEqual(ins[1][1].shape, new.constants["b"].shape)
        with self.assertRaises(ValueError):
            prepack(graph)
        with self.assertRaises(ValueError):
            prepack({1: p})

    def test_prefill_record(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines/m94"
        small = json.loads((root / "small.jsonl").read_text())
        wide = json.loads((root / "prefill.jsonl").read_text())
        self.assertEqual(wide["free_before"], wide["free_after"])
        self.assertEqual((wide["device"], wide["chunk_size"]), (1, 16))
        self.assertGreater(max(len(x["ids"]) for x in wide["samples"]), 16)

        def metrics(samples):
            return {
                tuple(x["ids"]): [
                    (s["token"], s["expected"], s["rmse"], s["cosine"], s["peak"])
                    for s in x["results"]
                ]
                for x in samples
            }

        self.assertEqual(metrics(wide["samples"]), metrics(small["reference"]))

    def test_hardware_records(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        for name, count in (("small", 3), ("large", 2)):
            record = json.loads((root / f"m94/{name}.jsonl").read_text())
            previous = json.loads((root / f"m84/{name}.jsonl").read_text())
            self.assertEqual(record["free_before"], record["free_after"])
            self.assertEqual(record["device"], 0)
            a, b = record["specs"]
            for k in ("groups", "steps", "arena_bytes", "width"):
                self.assertEqual(a[k], previous["specs"][1][k])
                self.assertEqual(a[k], b[k])
            for k in ("constant_bytes", "resident"):
                self.assertLess(b[k], a[k])
            self.assertEqual([x["first"] for x in record["pairs"]], [0, 1, 1, 0])
            for pair, old in zip(record["pairs"], previous["pairs"], strict=True):
                for k in ("ids", "tokens", "logits", "state"):
                    self.assertEqual(pair["original"][k], pair["scheduled"][k])
                    self.assertEqual(pair["original"][k], old["scheduled"][k])
            self.assertEqual(len(record["reference"]), count)
            for ref in record["reference"]:
                self.assertTrue(ref["results"])
                for step in ref["results"]:
                    self.assertEqual(step["token"], step["expected"])
                    self.assertGreaterEqual(step["cosine"], 0.9999)
                    self.assertLessEqual(step["rmse"], 0.03)
