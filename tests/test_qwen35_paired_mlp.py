"""Paired gate/up weight layout, prefill row selection and device regression."""

from pathlib import Path
import json
import unittest

import numpy as np

from conversion.block import Step
from conversion.g32e8 import encode, decode
from conversion.graph import _layout
from conversion.qwen35_layout import product
from conversion.qwen35_mlp import mlp_pack
from conversion.qwen35_paired_mlp import pack, quant, upgrade
from conversion.qwen35_prefill import expand
from conversion.qwen35_row import unpack
from conversion.xh2_link import link


def record(name):
    p = Path(__file__).resolve().parents[1] / "conversion/baselines/m178"
    return json.loads((p / f"{name}.jsonl").read_text())


class PairedMLPTest(unittest.TestCase):
    def test_quantize(self):
        rng = np.random.default_rng(178)
        x = rng.normal(size=(128, 1024)).astype("f")
        w = rng.normal(size=(8, 1024)).astype("f") / 128
        y = quant(w, x)
        self.assertEqual(y.shape, (8, 16, 64))
        a = decode(y).reshape(w.shape)
        b = decode(encode(w.astype("f2")))
        self.assertLess(np.linalg.norm(x @ (a - w).T), np.linalg.norm(x @ (b - w).T))
        for bad in (x[:0], x[:, 1:], x.astype("d"), x * 0, np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                quant(w, bad)
        with self.assertRaises(ValueError):
            upgrade({}, {})
        t = np.tile(y, (256, 1, 1))
        u = t[::-1]
        np.testing.assert_array_equal(unpack(pack(t, u)), np.stack((t, u)))

    def test_layout(self):
        full, tail = (
            Step(product(n), ("a", f"b{n}"), (f"ff.te{n}",)) for n in (2048, 1536)
        )
        pair = Step(
            mlp_pack(paired=True),
            ("ff.te2048", "ff.te1536"),
            tuple(f"out{i}" for i in range(4)),
        )
        self.assertTrue(link([pair.data] * 2, indexed=True))
        for chunk in (4, 8, 16):
            seq = expand([full, tail, pair], chunk)
            self.assertIsNone(next(seq)[1])
            self.assertIsNone(next(seq)[1])
            for i in range(chunk):
                data = mlp_pack(paired=True, row=i, chunk=chunk)
                self.assertEqual(next(seq), (pair, i, data))
                a, b = _layout(data)
                self.assertEqual([v.shape[-1] for _, v in a], [2048, 1536])
                self.assertEqual(len(b), 4)
                self.assertTrue(all(v.size == chunk * 4 * 2048 * 2 for _, v in a + b))
            with self.assertRaises(ValueError):
                next(seq)
        with self.assertRaisesRegex(ValueError, "distinct paired"):
            list(expand([full, pair]))

    def test_driver_replay(self):
        p = Path(__file__).resolve().parents[1] / "conversion/baselines/m181"
        a, b = [
            json.loads((p / f"{name}.jsonl").read_text()) for name in ("trace", "gguf")
        ]
        self.assertEqual(a["paired_mlp"], "m178weights.npz")
        self.assertTrue(b["teacher_forcing"])
        self.assertEqual(a["ids"], b["ids"])
        for d in (a, b):
            self.assertEqual(d["free_before"], d["free_after"])
            self.assertEqual(len(d["runs"]), 2)
        for run, replay in zip(a["runs"], b["runs"]):
            self.assertEqual(len(run["samples"]), 63)
            ids = [run["first"]] + [s["token"] for s in run["samples"][:-1]]
            self.assertEqual(ids, [s["input"] for s in replay["samples"]])
            for s in run["samples"]:
                self.assertEqual(s["node"], "/dev/xh2a_ipu0")
                self.assertEqual(s["counts"]["execute"], 1)
                self.assertEqual(s["counts"]["download_bytes"], 4)

    def test_board(self):
        k = record("kernels")
        self.assertTrue(k["paired"])
        self.assertEqual(len(k["tests"]), 10)
        self.assertTrue(all(t["guards"] and t["bitwise"] for t in k["tests"]))
        d = record("greedy")
        a, b = d["specs"]
        self.assertEqual(a["constant_bytes"] - b["constant_bytes"], 192 << 20)
        self.assertEqual(a["steps"] - b["steps"], 48)
        self.assertEqual(d["free_before"], d["free_after"])
        self.assertEqual(len(d["pairs"]), 8)
        for p in d["pairs"]:
            self.assertEqual(p["original"]["tokens"], p["scheduled"]["tokens"])
        self.assertEqual(
            [len(p["scheduled"]["missed"]) for p in d["long"]], [0, 3, 0, 3]
        )
        refs = [r for case in d["refs"][1] for r in case["results"]]
        self.assertEqual(len(refs), 8)
        self.assertTrue(all(r["token"] == r["expected"] for r in refs))
        self.assertGreater(max(r["rmse"] for r in refs), 0.03)
        paths = record("stream")["trials"]
        tokens = [[r["tokens"] for r in path["samples"]] for path in paths]
        self.assertEqual(tokens[0], tokens[1])
        self.assertEqual(tokens[2], [p["tokens"] for p in d["full"]] * 3)
