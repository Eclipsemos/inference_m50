"""Regression checks against the dual Qwen3.5-0.8B service from the README."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import unittest
from urllib.request import Request, urlopen


BASE = os.environ.get("M50_TEST_URL")


@unittest.skipUnless(BASE, "Set M50_TEST_URL to a running M50 /v1 endpoint")
class ChatAPI(unittest.TestCase):
    def request(self, prompt, **options):
        data = {
            "model": "qwen",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 16,
            **options,
        }
        request = Request(
            BASE.rstrip("/") + "/chat/completions",
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        return urlopen(request, timeout=60)

    def test_partial_value_block(self):
        # Decoding modifies packed V rows even before the logical end position.
        # A seeded request must reproduce its uncached output on every hit.
        answers = []
        for _ in range(3):
            with self.request(
                "介绍太阳系",
                seed=42,
                temperature=0.8,
                top_k=20,
                top_p=0.8,
                frequency_penalty=0.3,
                presence_penalty=0.5,
                repeat_penalty=1.2,
            ) as response:
                body = json.load(response)
            answers.append(body["choices"][0]["message"]["content"])
        self.assertTrue(answers[0])
        self.assertEqual(len(set(answers)), 1)
        usage = body["usage"]
        self.assertEqual(
            usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]
        )

    def test_shared_block(self):
        prefix = "我的代号是蓝鲸。" + "这是一段用来填充上下文的文字。" * 65
        for question in ("我的代号是什么？只回答代号。", "请只回答开头提到的代号。"):
            with self.request(prefix + question) as response:
                body = json.load(response)
            self.assertIn("蓝鲸", body["choices"][0]["message"]["content"])
        self.assertGreaterEqual(
            body["usage"]["prompt_tokens_details"]["cached_tokens"], 512
        )

    def test_stream_pool(self):
        def run(_):
            with self.request(
                "请简要介绍太阳系的八颗行星。",
                stream=True,
                stream_options={"include_usage": True},
            ) as response:
                events = [
                    line[6:].strip() for line in response if line.startswith(b"data: ")
                ]
                device = response.getheader("X-M50-Device")
            self.assertEqual(events[-1], b"[DONE]")
            self.assertGreater(json.loads(events[-2])["usage"]["completion_tokens"], 0)
            self.assertIn(
                json.loads(events[-3])["choices"][0]["finish_reason"],
                ("length", "stop"),
            )
            return device

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(set(pool.map(run, range(4))), {"0", "1"})


if __name__ == "__main__":
    unittest.main()
