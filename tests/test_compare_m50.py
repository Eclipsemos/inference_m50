from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from conversion.compare_m50 import PROMPTS, measure


class Compare(unittest.TestCase):
    def test_suppress_eos(self):
        import numpy as np
        from conversion.compare_m50 import EOS, run
        from conversion.qwen35_greedy import top
        from inference.sampling import greedy

        for dtype in (np.float16, np.float32):
            for sign in (-1, 1):
                x = np.full((1, 248320), sign * 10, dtype=dtype)
                x[0, [248044, 248045, 248046]] += [3, 1, 2]
                saved = x.copy()
                self.assertEqual(greedy(x), 248044)
                self.assertEqual(greedy(x, exclude=EOS), 248045)
                np.testing.assert_array_equal(x, saved)
                x[0, 248044] -= 4
                self.assertEqual(greedy(x), 248046)
                self.assertEqual(greedy(x, exclude=EOS), 248045)
        sizes = (2048, 512)
        self.assertNotEqual(top(sizes, 245760), top(sizes, 245760, suppress_eos=True))
        self.assertEqual(top(sizes, 0), top(sizes, 0, suppress_eos=True))
        with self.assertRaisesRegex(ValueError, "EOS"):
            run(None, None, None, 0, 1, 224, gguf_greedy=True, suppress_eos=True)

    def test_gguf_diagnostics(self):
        from conversion.compare_m50 import divergence

        a = dict(ids=[2], tokens=[0, 3, 2])
        b = dict(ids=[2], tokens=[0, 4, 1])
        trials = [dict(samples=[a, a]), dict(samples=[a, b])]
        self.assertEqual(
            divergence(trials), [dict(request=1, offset=1, vendor=3, driver=4)]
        )
        self.assertEqual(divergence([trials[0]] * 2), [])
        for alternate in (dict(ids=[3], tokens=a["tokens"]), dict(ids=[2], tokens=[0])):
            with self.assertRaises(ValueError):
                divergence([trials[0], dict(samples=[a, alternate])])

    def test_context_bound(self):
        from unittest.mock import Mock
        from conversion.compare_m50 import Stream, MAX_OUTPUT, run

        self.assertEqual(max(map(len, PROMPTS)) + MAX_OUTPUT - 1, 256)
        for n in (224, MAX_OUTPUT, MAX_OUTPUT + 1, 224.0):
            request = Mock(path="/completion", wfile=BytesIO())
            data = json.dumps(dict(prompt=PROMPTS[0], n_predict=n)).encode()
            request.rfile = BytesIO(data)
            request.headers = {"Content-Length": str(len(data))}
            request.server.tokenizer = None
            request.server.generate = Mock(return_value=iter([1] * int(n)))
            Stream.do_POST(request)
            if type(n) is int and n <= MAX_OUTPUT:
                rows = [
                    json.loads(v[6:])
                    for v in request.wfile.getvalue().splitlines()
                    if v
                ]
                self.assertTrue(rows[-1]["stop"])
                self.assertEqual(len(rows), n + 1)
                self.assertEqual(rows[-1]["tokens_predicted"], n)
            else:
                request.send_error.assert_called_once_with(400)
                request.server.generate.assert_not_called()
                with self.assertRaisesRegex(ValueError, "trial length"):
                    run(None, None, None, 0, 1, n)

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
        request.server.tokenizer = None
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

    def test_compiled_text_requires_tokenizer(self):
        from conversion.compare_m50 import run

        args = (None, None, None, 0, 1, 2)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            run(*args, text=True)
        for opts in (dict(text=True, gguf_only=True), dict(text=False)):
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                run(*args, tokenizer_path=Path("tokenizer.json"), **opts)

    def test_compiled_text_stream(self):
        base = Path(__file__).resolve().parents[1] / "conversion/baselines/m194"
        ids, text = [
            json.loads((base / f"{key}.jsonl").read_text(encoding="utf8"))
            for key in ("ids", "text")
        ]
        self.assertFalse(ids["project_text"])
        self.assertTrue(text["project_text"])
        self.assertEqual(len(text["compiled_options"]["tokenizer_sha256"]), 64)
        self.assertEqual(text["trials"][-1]["backend"], "compiled")
        for a, b in zip(ids["trials"], text["trials"], strict=True):
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(b["free_after"], text["free_before"])
            self.assertEqual(len(b["samples"]), 10)
            for x, y in zip(a["samples"], b["samples"], strict=True):
                self.assertEqual(x["tokens"], y["tokens"])
                self.assertEqual(len(y["tokens"]), 32)
                self.assertTrue(y["content"])

    def test_text_comparison(self):
        base = Path(__file__).resolve().parents[1] / "conversion/baselines/m182"
        d = json.loads((base / "text.jsonl").read_text())
        self.assertTrue(d["project_text"])
        a, b, c = d["trials"]
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertNotEqual(a["sha256"], c["sha256"])
        for key in ("content", "tokens"):
            self.assertEqual(
                [s[key] for s in a["samples"]], [s[key] for s in b["samples"]]
            )
        for t in d["trials"]:
            self.assertEqual(t["free_after"], d["free_before"])
            self.assertEqual(len(t["samples"]), 10)
            self.assertTrue(
                all(s["content"] and len(s["tokens"]) == 32 for s in t["samples"])
            )

    def test_vendor_builds(self):
        base = Path(__file__).resolve().parents[1] / "conversion/baselines/m182"
        old, new = [
            json.loads((base / f"{name}.jsonl").read_text())
            for name in ("stream", "packed")
        ]
        self.assertEqual(
            [t["backend"] for t in new["trials"]],
            ["vendor", "driver", "driver_extra", "driver_extra"],
        )
        for a, b in zip(old["trials"], new["trials"], strict=True):
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(b["free_after"], new["free_before"])
            self.assertEqual([s["ids"] for s in b["samples"]], list(PROMPTS) * 4)
            self.assertEqual(
                [s["tokens"] for s in a["samples"]], [s["tokens"] for s in b["samples"]]
            )
        for k, name in enumerate(("m2", "kv8"), 2):
            d = json.loads((base / f"{name}.jsonl").read_text())
            self.assertEqual(d["model"], new["trials"][k]["model"])
            self.assertEqual(d["upload_bytes"], 3584)
            self.assertEqual(d["n"] * len(d["pairs"]), 192)
            for pair in d["pairs"]:
                for key in ("tokens", "logits"):
                    self.assertEqual(pair["original"][key], pair["packed"][key])

    def test_long_stream(self):
        from conversion.compare_m50 import divergence, EOS

        root = Path(__file__).resolve().parents[1] / "conversion/baselines"
        old = json.loads((root / "m251/mismatch.jsonl").read_text(encoding="utf8"))
        new = json.loads((root / "m252/stream.jsonl").read_text(encoding="utf8"))
        self.assertEqual(divergence(old["trials"]), old["gguf_divergence"])
        self.assertEqual([r["driver"] for r in old["gguf_divergence"]], [EOS[0]] * 2)
        self.assertEqual(divergence(new["trials"]), [])
        self.assertEqual(new["project_excluded_ids"], list(EOS))
        for a, b in zip(old["trials"], new["trials"], strict=True):
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(b["free_after"], new["free_before"])
            self.assertEqual([s["ids"] for s in b["samples"]], list(PROMPTS) * 2)
            for s in b["samples"]:
                self.assertEqual(len(s["tokens"]), 224)
                self.assertTrue(set(EOS).isdisjoint(s["tokens"]))
                self.assertAlmostEqual(s["decode_tps"], 223 / (s["last"] - s["first"]))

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
