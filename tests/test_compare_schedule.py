import json
from pathlib import Path
import unittest

from conversion.compare_schedule import PROMPTS
from conversion.verify_qwen35 import VOCAB


ROOT = Path(__file__).resolve().parents[1] / "conversion/baselines"


class PairTest(unittest.TestCase):
    def test_paired_records(self):
        for label, width, n in (
            ("small", 1024, 6),
            ("large", 2048, 4),
            ("intermediate", 2048, 4),
        ):
            row = json.loads((ROOT / f"m84/{label}.jsonl").read_text())
            self.assertEqual(row["free_before"], row["free_after"])
            self.assertEqual(
                (row["device"], row["chunk"], row["rounds"], row["n"]), (0, 4, 2, n)
            )
            a, b = row["specs"]
            self.assertEqual((a["width"], b["width"]), (width, width))
            self.assertEqual(a["steps"], b["steps"])
            self.assertEqual(a["constant_bytes"], b["constant_bytes"])
            self.assertLess(b["groups"], a["groups"])
            if label != "intermediate":
                self.assertLess(b["arena_bytes"], 125_000_000)
            self.assertEqual([p["first"] for p in row["pairs"]], [0, 1, 1, 0])
            for pair, ids in zip(row["pairs"], PROMPTS * 2, strict=True):
                x, y = pair["original"], pair["scheduled"]
                self.assertEqual(x["ids"], ids)
                self.assertEqual(len(x["tokens"]), n)
                self.assertEqual(
                    set(x["state"]), {"keys", "values", "history", "state"}
                )
                for key in ("ids", "tokens", "logits", "state"):
                    self.assertEqual(x[key], y[key])
                for s in (x, y):
                    self.assertEqual(len(s["seconds"]), n)
                    self.assertGreater(min(s["seconds"]), 0)

    def test_final_2b_cpu_reference(self):
        final = json.loads((ROOT / "m84/large.jsonl").read_text())
        old = json.loads((ROOT / "m78/sathex.jsonl").read_text())
        saved = json.loads((ROOT / "m84/reloaded.jsonl").read_text())
        self.assertEqual(saved["free_before"], saved["free_after"])
        for key in ("groups", "steps", "arena_bytes", "constant_bytes"):
            self.assertEqual(saved[key], final["specs"][1][key])
        for x, y, z in zip(
            old["samples"], final["reference"], saved["samples"], strict=True
        ):
            self.assertEqual(x["ids"], y["ids"])
            self.assertEqual(x["ids"], z["ids"])
            self.assertEqual(y["logits_per_step"], VOCAB)
            for s, t, u in zip(x["results"], y["results"], z["results"], strict=True):
                self.assertEqual(t["token"], s["expected"])
                self.assertEqual(u["token"], s["expected"])
                for key in ("rmse", "cosine", "peak"):
                    self.assertEqual(t[key], s[key])
                    self.assertEqual(u[key], s[key])
