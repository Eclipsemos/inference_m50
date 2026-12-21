"""Offline compilation, checkpoint import and M50 text generation checks."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from conversion.qwen35 import (
    TABLE,
    VOCAB,
    TextModel,
    compile_text,
    fp32,
    read_weights,
    validate,
)
from conversion.verify_qwen35 import compare

BASE = Path(__file__).resolve().parents[1] / "conversion/baselines/m61"


def synthetic():
    # A single broadcast element per tensor avoids allocating a 1.5 GB model.
    data = json.loads((BASE / "fixture.json").read_text())
    weights = {}
    for name, (kind, shape) in data["tensors"].items():
        value = np.broadcast_to(np.zeros((), {"BF16": "i2", "F32": "f4"}[kind]), shape)
        if not name.startswith("layers."):
            weights[name] = value
            continue
        for i, layer in enumerate(data["text_config"]["layer_types"]):
            prototype = "3" if layer == "full_attention" else "0"
            if name.split(".")[1] == prototype:
                weights[f"layers.{i}." + name.split(".", 2)[2]] = value
    return data["text_config"], weights


class Text(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, weights = synthetic()
        with (
            TemporaryDirectory() as tmp,
            patch("conversion.qwen35.read_weights", return_value=weights),
        ):
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(dict(text_config=cfg)))
            (root / "model.safetensors").touch()
            cls.programs = compile_text(root)

    def test_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            meta = dict(dtype="BF16", shape=[2], data_offsets=[0, 4])

            def write():
                header = json.dumps(
                    {"model.language_model.x": meta, "model.visual.y": {}}
                ).encode()
                path.write_bytes(
                    struct.pack("<Q", len(header))
                    + header
                    + struct.pack("<HH", 0x3F80, 0xC020)
                )

            write()
            values = read_weights(path)
            self.assertEqual(list(values), ["x"])
            np.testing.assert_array_equal(fp32(values.pop("x")), [1, -2.5])
            for changes in (
                dict(data_offsets=[1, 5]),
                dict(shape=[3], data_offsets=[0, 4]),
                dict(dtype="I8"),
            ):
                meta.update(changes)
                write()
                with self.assertRaises(ValueError):
                    read_weights(path)

    def test_architecture(self):
        cfg, _ = synthetic()
        validate(cfg)
        with self.assertRaises(ValueError):
            validate(dict(cfg, tie_word_embeddings=False))
        cfg["rope_parameters"]["partial_rotary_factor"] = 1
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_full_program(self):
        p = self.programs[0]
        self.assertEqual(p.steps[0].inputs, ("token", TABLE))
        self.assertEqual(p.steps[-1].inputs, ("final", TABLE))
        self.assertEqual(p.outputs, ("logits",))
        self.assertEqual(p.plan["feeds"], ["phase", "position", "token"])
        self.assertEqual(p.plan["steps"], 537)
        self.assertEqual(p.plan["constant_bytes"], 1505783552)
        self.assertEqual(p.plan["cache_bytes"], 26492928)
        expected = {
            f"layers.{i}.{key}"
            for i in range(24)
            for key in (("state", "history") if i % 4 != 3 else ("keys", "values"))
        }
        self.assertEqual(set(p.plan["cache"]), expected)
        self.assertTrue(expected.isdisjoint(p.plan["allocation"]))

    def test_reset_and_generation(self):
        with patch("conversion.compile_graph.rt.Option"):
            model = TextModel(self.programs)
        self.assertEqual(model.capacity, 256)
        pipe = Mock()
        model.session.pipelines[0] = pipe
        scores = np.zeros((1, VOCAB), np.float32)
        scores[0, 248046] = 1
        pipe.read.return_value = scores
        self.assertEqual(list(model.generate([1, 2, 3], 5)), [248046])
        self.assertEqual(
            [c.kwargs["skip_tail"] for c in pipe.run.call_args_list], [2, 2, 0]
        )
        self.assertEqual(model.position, 3)
        for token in (-1, VOCAB, True):
            with self.assertRaises(ValueError):
                model.forward(token)
        with self.assertRaises(ValueError):
            list(model.generate([1], 254))
        model.session.state = {
            k: Mock() for k in self.programs[0].plan["cache"] + [TABLE]
        }
        model.reset()
        self.assertEqual(model.position, 0)
        for k, v in model.session.state.items():
            self.assertEqual(v.set_zero.call_count, int(k != TABLE))

    def test_bad_scores(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.npz"
            ref = np.zeros((1, VOCAB), np.float32)
            ref[0, 1] = 1
            np.savez(path, ids=[22], generated=[1], logits=ref)
            model = Mock()
            model.forward.return_value = np.full(VOCAB, np.nan)
            with self.assertRaises(ValueError):
                compare(model, path)

    def test_cards(self):
        rows = [json.loads(x) for x in (BASE / "sathex.jsonl").read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        expected = {
            (760, 6511, 314, 9338, 369): [11751, 13, 198],
            (96328, 102357, 96878): [101857, 97035, 10992],
        }
        for row in rows:
            self.assertEqual(row["free_before"], row["free_after"])
            for k in ("steps", "cache_bytes", "constant_bytes", "arena_bytes"):
                self.assertEqual(row[k], self.programs[0].plan[k])
            self.assertEqual({tuple(s["ids"]) for s in row["samples"]}, set(expected))
            for sample in row["samples"]:
                self.assertEqual(sample["logits_per_step"], VOCAB)
                results = sample["results"]
                self.assertEqual(
                    [r["token"] for r in results], expected[tuple(sample["ids"])]
                )
                for r in results:
                    self.assertEqual(r["token"], r["expected"])
                    self.assertLess(r["peak"], 3e-5)
                    self.assertLess(r["rmse"], 6e-6)
                    self.assertGreater(r["cosine"], 0.999999)
