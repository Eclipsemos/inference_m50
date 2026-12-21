import json
from pathlib import Path
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from conversion.verify_dual import pair, check


class DualService(unittest.TestCase):
    def test_recompiled_scores(self):
        root = Path(__file__).resolve().parents[1] / "conversion/baselines"

        def read(name):
            return [json.loads(x) for x in (root / name).read_text().splitlines()]

        actual = read("m69/scores.jsonl")
        self.assertEqual([r["device"] for r in actual], [0, 1])
        for now, old in zip(actual, read("m66/sathex.jsonl"), strict=True):
            self.assertEqual(now["free_before"], now["free_after"])
            for sample, ref in zip(now["samples"], old["samples"], strict=True):
                self.assertEqual(sample["ids"], ref["ids"])
                for step, want in zip(sample["results"], ref["results"], strict=True):
                    for key in ("token", "expected", "rmse", "peak", "cosine"):
                        self.assertEqual(step[key], want[key])

    def test_distinct(self):
        with (
            ThreadPoolExecutor(2) as executor,
            patch("conversion.verify_dual.completion", return_value=dict(device=0)),
        ):
            with self.assertRaises(ValueError):
                pair(executor, "", False)
        with self.assertRaises(ValueError):
            check(None, None, 1)

    def test_dual(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m69/sathex.jsonl"
        )
        row = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(row["free_before"], row["free_after"])
        self.assertEqual(len(row["free_before"]), 2)
        for a, b in zip(row["free_before"], row["free_loaded"], strict=True):
            self.assertGreater(a, b)
        self.assertGreaterEqual(row["rounds"], 3)
        self.assertEqual(len(row["samples"]), row["rounds"] * 2)
        for i, sample in enumerate(row["samples"]):
            replies = sample["responses"]
            self.assertEqual([x["device"] for x in replies], [0, 1])
            for r in replies:
                self.assertEqual(
                    r["cached_tokens"], (21 if i % 2 else 4) if i >= 2 else 0
                )
                self.assertEqual(
                    r["token_ids"], [98116, 248046] if i % 2 else [11751, 13, 198]
                )
                self.assertEqual(r["text"], "北京" if i % 2 else " Paris.\n")
                self.assertGreater(r["first_seconds"], 0)
                self.assertLessEqual(r["first_seconds"], r["seconds"])
                self.assertLessEqual(r["seconds"], sample["seconds"])
