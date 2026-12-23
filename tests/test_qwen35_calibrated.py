"""Check calibration, on-device decode and the fixed-history comparison."""

import json
from pathlib import Path
import unittest
import numpy as np

from conversion.calibrate_head import CALIBRATION
from conversion.compare_head import CASES
from conversion.g32e8 import LANES
from conversion.qwen35_calibrated import order, gather, upgrade
from conversion.xh2_link import link


def evidence(name):
    folder = Path(__file__).resolve().parents[1] / "conversion/baselines/m177"
    return json.loads((folder / f"{name}.jsonl").read_text())


class CalibrationTest(unittest.TestCase):
    def test_order(self):
        self.assertFalse(set(CALIBRATION) & set(CASES))
        rng = np.random.default_rng(177)
        x = rng.normal(size=(12, 1024)).astype("f")
        idx = order(x)
        reduced = np.isin(np.arange(1024) % 64, LANES)
        self.assertEqual(reduced.sum(), 256)
        self.assertEqual(idx.dtype, np.int32)
        np.testing.assert_array_equal(np.sort(idx), np.arange(1024))
        expected = np.argsort(np.mean(x.astype("f8") ** 2, axis=0))[:256]
        np.testing.assert_array_equal(idx[reduced], np.sort(expected))
        self.assertTrue(link([gather()], indexed=True))
        for bad in (
            x[:0],
            x[:, :-1],
            x.astype("d"),
            x.ravel(),
            np.full_like(x, np.nan),
        ):
            with self.assertRaises(ValueError):
                order(bad)
        with self.assertRaises(ValueError):
            upgrade({}, x)

    def test_compensated_order(self):
        from unittest.mock import patch
        from conversion.qwen35_calibrated import compensate
        from conversion.qwen35 import fp32

        x = np.arange(2048, dtype="f").reshape(2, 1024)
        row = np.arange(1024, dtype="i2") + 0x3000
        table = np.broadcast_to(row, (248320, 1024))

        def capture(w, calibration, damp):
            self.assertEqual(damp, 0.55)
            np.testing.assert_array_equal(w[0], fp32(row)[order(x)])
            np.testing.assert_array_equal(calibration, x[:, order(x)])
            return np.zeros((4096, 1), "i1")

        with (
            patch("conversion.qwen35_paired_mlp.quant", side_effect=capture),
            patch("conversion.qwen35_paired_mlp.pack", return_value=None),
        ):
            it = compensate(table, x, (7,))
            self.assertEqual(next(it)[0], "logits.b16384_0")
            it = compensate(table, x, (0, 5, 6, 7))
            self.assertEqual(next(it)[0], "logits.b0_0")
        with self.assertRaises(ValueError):
            next(compensate(table, x, (1,)))

    def test_shard_damping(self):
        from unittest.mock import patch
        from conversion.qwen35_calibrated import compensate

        x = np.ones((2, 1024), "f")
        table = np.broadcast_to(np.int16(0), (248320, 1024))
        with (
            patch(
                "conversion.qwen35_paired_mlp.quant", return_value=np.empty((4096, 1))
            ) as quant,
            patch("conversion.qwen35_paired_mlp.pack", return_value=None),
        ):
            keys = list(dict(compensate(table, x, (5, 6, 7), damping=[(5, 0.05)])))
            self.assertEqual(len(keys), 56)
            for key, call in zip(keys, quant.call_args_list, strict=True):
                shard = int(key.split(".b")[1].split("_")[0]) // 16384
                self.assertEqual(call.kwargs["damp"], 0.05 if shard == 5 else 0.55)
        for invalid in (
            [(5, 0.1), (5, 0.2)],
            [(1, 0.1)],
            [(0, 1)],
            [(5, 0)],
            [(5, float("nan"))],
            [(5, 1.1)],
            [(5, True)],
            [(5.0, 0.1)],
        ):
            with self.assertRaises(ValueError):
                next(compensate(table, x, (5, 6, 7), damping=invalid))

    def test_multilingual_histories(self):
        from conversion.verify_head_history import history

        folder = Path(__file__).resolve().parents[1] / "conversion/baselines/m240"

        def read(name):
            return json.loads((folder / (name + ".jsonl")).read_text())

        for trial, ref, count in (
            ("greedy", "multilingual", 30),
            ("seventh", "reference", 32),
        ):
            cases = read(trial)["cases"]
            samples = read(ref)["samples"]
            self.assertEqual(len(samples), 8)
            hits = 0
            for case, sample in zip(cases, samples, strict=True):
                ids, forced, candidate = history(case)
                self.assertEqual(
                    (ids, forced, candidate),
                    (sample["ids"], sample["forced"], sample["candidate"]),
                )
                self.assertEqual(forced, sample["bf16"])
                hits += sum(
                    a == b for a, b in zip(candidate, sample["bf16"], strict=True)
                )
            self.assertEqual(hits, count)
        for token in (False, -1, 248320):
            with self.assertRaises(ValueError):
                history(dict(ids=[1], results=[dict(original=1, scheduled=token)]))

    def test_quality(self):
        d = evidence("greedy")
        self.assertEqual(d["free_before"], d["free_after"])
        a, b = d["specs"]
        self.assertEqual(a["constant_bytes"] - b["constant_bytes"], 16 * 2**20 - 4096)
        refs = [r for group in d["reference"] for r in group["results"]]
        self.assertEqual(len(refs), 8)
        for row in refs:
            self.assertEqual(row["expected"], row["token"])
            self.assertLessEqual(row["rmse"], 0.03)
            self.assertGreaterEqual(row["cosine"], 0.9999)
        results = [r for case in d["cases"] for r in case["results"]]
        self.assertEqual(len(results), 32)
        for row in results:
            self.assertEqual(row["original"], row["scheduled"])
        self.assertEqual(len(d["pairs"]), 8)
        for i, pair in enumerate(d["pairs"]):
            for k in ("tokens", "state"):
                self.assertEqual(pair["original"][k], pair["scheduled"][k])
                self.assertEqual(pair["scheduled"][k], d["full"][i % 2][k])

    def test_trace(self):
        a, b = evidence("trace"), evidence("gguf")
        self.assertTrue(b["teacher_forcing"])
        for d in a, b:
            self.assertEqual(len(d["runs"]), 2)
            self.assertEqual(d["free_before"], d["free_after"])
            for run in d["runs"]:
                self.assertEqual(len(run["samples"]), 63)
                for s in run["samples"]:
                    self.assertEqual(s["node"], "/dev/xh2a_ipu0")
                    self.assertEqual(s["counts"]["execute"], 1)
        for run, ref in zip(a["runs"], b["runs"], strict=True):
            ids = [run["first"]] + [s["token"] for s in run["samples"][:-1]]
            self.assertEqual(ids, [s["input"] for s in ref["samples"]])
        stream = evidence("stream")
        tokens = []
        for trial in stream["trials"]:
            self.assertEqual(trial["free_after"], stream["free_before"])
            self.assertEqual(len(trial["samples"]), 6)
            tokens.append([s["tokens"] for s in trial["samples"]])
            for row in trial["samples"]:
                self.assertEqual(len(row["tokens"]), 32)
        self.assertEqual(tokens[0], tokens[1])
        self.assertEqual(
            tokens[2], [r["tokens"] for r in evidence("greedy")["full"]] * 3
        )
