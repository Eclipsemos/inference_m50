"""Validate the long prompt generator and exact-match checks."""

import unittest

from inference.retrieve_30b import cases, result


class RetrievalTests(unittest.TestCase):
    def test_cases(self):
        prompts = list(cases())
        self.assertEqual(len(prompts), 9)
        self.assertEqual(len({p for _, _, p in prompts}), 9)
        for n, answer, prompt in prompts:
            size = {995: 54, 3947: 218, 15323: 850}[n]
            lines = prompt.splitlines()
            self.assertEqual(len(lines), size + 2)
            self.assertIn(answer, lines[1 + size // 3])

    def test_measurement(self):
        n, answer, _ = next(cases())
        message = dict(content=answer)
        timings = dict(
            cache_n=0, prompt_n=n, prompt_ms=1000, predicted_n=7, predicted_ms=350
        )
        response = dict(
            usage=dict(prompt_tokens=n),
            timings=timings,
            choices=[dict(message=message, finish_reason="stop")],
        )
        self.assertTrue(result(response, n, answer)["correct"])
        message["content"] += "\n"
        self.assertFalse(result(response, n, answer)["correct"])
        with self.assertRaises(ValueError):
            result(response, n + 1, answer)
        timings["cache_n"] = 1
        with self.assertRaises(ValueError):
            result(response, n, answer)
