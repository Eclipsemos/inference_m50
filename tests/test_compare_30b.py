"""Check matched HLIELLama timing aggregation and workload rejection."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inference.compare_30b import capture, summarize, timing


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.response = dict(
            model="qwen",
            usage=dict(prompt_tokens=29, completion_tokens=256),
            timings=dict(
                cache_n=0,
                prompt_n=29,
                predicted_n=256,
                prompt_ms=223.091,
                predicted_ms=25845.676,
            ),
        )

    def test_nonmatching_run(self):
        for name, value in (("cache_n", 1), ("predicted_n", 255), ("prompt_ms", 0)):
            with self.subTest(name=name):
                row = dict(self.response)
                row["timings"] = {**row["timings"], name: value}
                with self.assertRaises(ValueError):
                    timing(row)

    def test_board_medians(self):
        base = Path(__file__).resolve().parents[1] / "conversion/baselines/qwen30b-m50"
        saved = json.loads((base / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["official"]["template"], saved["adapted"]["template"])
        for name in ("official", "adapted"):
            report = summarize([base / name / f"run{i}" for i in range(5)])
            self.assertEqual(report["model"], saved[name]["model"])
            for key, value in report["median"].items():
                self.assertAlmostEqual(value, saved[name]["median"][key])

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            raw = io.BytesIO(json.dumps(self.response).encode())
            with patch("inference.compare_30b.urlopen", return_value=raw) as post:
                capture("http://localhost/v1", "qwen", path)
            body = json.loads(post.call_args.args[0].data)
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["max_tokens"], 256)
            report = summarize([path])["median"]
            self.assertAlmostEqual(report["prefill_tokens_s"], 129.99, places=2)
            self.assertAlmostEqual(report["decode_tokens_s"], 9.90, places=2)
            self.assertAlmostEqual(report["e2e_tokens_s"], 9.82, places=2)
            (path / "request-meta.json").write_text("{}")
            with self.assertRaises(ValueError):
                summarize([path])
