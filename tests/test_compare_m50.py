from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from conversion.compare_m50 import PROMPTS, measure


class Compare(unittest.TestCase):
    def test_timeout_keeps_partial_count(self):
        from unittest.mock import Mock
        from conversion.compare_m50 import Stream

        def generate(ids, n):
            yield 1
            raise TimeoutError("driver")

        request = Mock(path="/completion", wfile=BytesIO())
        payload = json.dumps(dict(prompt=PROMPTS[0], n_predict=32)).encode()
        request.rfile = BytesIO(payload)
        request.headers = {"Content-Length": str(len(payload))}
        request.server.generate = generate
        with self.assertRaisesRegex(RuntimeError, "after 1/32 outputs") as exc:
            Stream.do_POST(request)
        self.assertIsInstance(exc.exception.__cause__, TimeoutError)
        self.assertNotIn(b'"stop": true', request.wfile.getvalue())

    def test_incomplete(self):
        for data in [
            [],
            [
                dict(
                    tokens=[1],
                    stop=True,
                    tokens_evaluated=1,
                    tokens_predicted=1,
                    timings=dict(cache_n=1),
                )
            ],
        ]:
            stream = BytesIO(
                b"".join(b"data: " + json.dumps(x).encode() + b"\n" for x in data)
            )
            with patch("conversion.compare_m50.urlopen", return_value=stream):
                with self.assertRaises(ValueError):
                    measure("http://127.0.0.1", [1], 2)

    def test_results(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m79/sathex.jsonl"
        )
        row = json.loads(path.read_text())
        self.assertEqual(row["device"], 0)
        self.assertEqual((row["rounds"], row["n"]), (3, 8))
        self.assertEqual(
            [r["backend"] for r in row["trials"]], ["vendor", "driver", "compiled"]
        )
        vendor, driver, compiled = row["trials"]
        self.assertEqual(vendor["sha256"], driver["sha256"])
        self.assertNotEqual(vendor["sha256"], compiled["sha256"])
        self.assertEqual(
            [s["tokens"] for s in vendor["samples"]],
            [s["tokens"] for s in driver["samples"]],
        )
        for trial in row["trials"]:
            self.assertEqual(trial["free_after"], row["free_before"])
            self.assertLess(trial["free_loaded"][0], row["free_before"][0])
            self.assertEqual(trial["free_loaded"][1], row["free_before"][1])
            for s, ids in zip(trial["samples"], PROMPTS * 3, strict=True):
                self.assertEqual(s["ids"], ids)
                self.assertEqual(len(s["tokens"]), 8)
                self.assertGreater(s["first"], 0)
                self.assertGreaterEqual(s["total"], s["last"])
                self.assertAlmostEqual(s["decode_tps"], 7 / (s["last"] - s["first"]))
