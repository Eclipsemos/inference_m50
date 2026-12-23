"""Driver greedy selection, fallback and board evidence."""

import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from conversion.fp16_top import STRIPE, VOCAB, build
from conversion.graph import _layout
from inference.engine import QwenEngine
from inference.sampling import Sampling
from inference import xh2_runtime as rt


def record(name, version=183):
    p = Path(__file__).resolve().parents[1] / f"conversion/baselines/m{version}"
    return json.loads((p / f"{name}.jsonl").read_text())


class TestFp16Top(unittest.TestCase):
    def test_layout(self):
        ins, outs = _layout(build())
        self.assertEqual(
            ins[0][1], rt.Info((1, 1, VOCAB), (496640, 496640, 2), np.float16, 496640)
        )
        self.assertEqual(outs[0][1], rt.Info((32, 2), (8, 4), np.int32, 256))

    def test_selector(self):
        f = rt.DecodeFrame.__new__(rt.DecodeFrame)
        f.selector = Mock()
        f.selector_table = f.selector.io
        f.module = Mock()
        f._upload = Mock()
        f.best_out = Mock()
        f.best = np.zeros((32, 2), np.int32)
        f.embedding = range(VOCAB)
        f.best[2:4, 0] = 1
        f.best[:, 1] = STRIPE * np.arange(32) + 1
        with patch.object(rt, "run_group") as group:
            self.assertEqual(f.greedy_step(1, 2), 2 * STRIPE + 1)
            group.assert_called_once_with([f.module, f.selector], prepared=True)
            f.best[2, 1] = 3 * STRIPE
            with self.assertRaisesRegex(ValueError, "Invalid device token"):
                f.greedy_step(1, 2)
            f.selector.io = None
            with self.assertRaisesRegex(ValueError, "rebound"):
                f.greedy_step(1, 2)

    def test_dispatch(self):
        e = QwenEngine.__new__(QwenEngine)
        e.context = 256
        e.block = 1
        e.decode_frame = Mock()
        e.enable_device_greedy(b"test")
        scores = np.array([1, 4, 0], np.float16)
        e._prompt = Mock(return_value=(scores, None))
        e.decode_frame.greedy_step.return_value = 2
        e.decode_frame.step.return_value = scores
        for cfg in (Sampling(), Sampling(top_k=1, temperature=0.7)):
            self.assertEqual(list(e.generate([0], set(), 3, settings=cfg)), [1, 2, 2])
        for cfg in (
            Sampling(temperature=0.5, seed=5),
            Sampling(repeat_penalty=1.2),
            Sampling(frequency_penalty=0.2),
            Sampling(presence_penalty=0.1),
        ):
            list(e.generate([0], set(), 3, settings=cfg))
        self.assertEqual(e.decode_frame.greedy_step.call_count, 4)
        self.assertEqual(e.decode_frame.step.call_count, 8)

    def test_board(self):
        d = record("verify")
        self.assertEqual(d["free_before"], d["free_after"])
        self.assertEqual(len(d["cases"]), 10)
        self.assertEqual(d["cases"]["last"], VOCAB - 1)
        self.assertEqual(d["cases"]["tie"], STRIPE)
        self.assertEqual(d["cases"]["all_bits"], 0x7C01)
        for run in d["runs"]:
            self.assertEqual(len(run["pairs"]), 6)
            for p in run["pairs"]:
                self.assertEqual(p["host"]["tokens"], p["device"]["tokens"])
                self.assertEqual(len(p["device"]["tokens"]), 64)
            self.assertEqual(len(run["trace"]), 16)
            for row in run["trace"]:
                self.assertEqual(row["counts"]["download_bytes"], 256)
                self.assertEqual(row["counts"]["execute"], 1)
                self.assertEqual(row["counts"]["launch"], 2)
        old, new = record("text", 182), record("text")
        self.assertTrue(new["gguf_greedy"])
        for a, b in zip(old["trials"], new["trials"], strict=True):
            self.assertEqual(a["sha256"], b["sha256"])
            for x, y in zip(a["samples"], b["samples"], strict=True):
                for key in ("tokens", "content", "ids"):
                    self.assertEqual(x[key], y[key])
        d = record("api")
        for a, b in zip(d["host"], d["device"], strict=True):
            self.assertEqual(a["text"], b["text"])
            self.assertEqual(a["usage"], b["usage"])
            self.assertEqual(a["usage"]["completion_tokens"], 64)
