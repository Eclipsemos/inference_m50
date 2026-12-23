import unittest
import json
from pathlib import Path
from unittest.mock import Mock, patch

from conversion.serve_qwen35 import MODEL, Pool, parse, Worker


class Service(unittest.TestCase):
    def test_validation(self):
        tok = Mock()
        tok.encode.return_value.ids = [2, 3]
        payload = dict(model=MODEL, prompt="hello", max_tokens=2)
        self.assertEqual(parse(payload, False, tok, 3), ([2, 3], 2))
        for args in [
            dict(stream=True),
            dict(temperature=0.1),
            dict(max_tokens=True),
            dict(n=True),
            dict(prompt=[]),
            dict(prompt=" "),
            dict(max_tokens=3),
            dict(model="other"),
            dict(foo="bad"),
        ]:
            with self.assertRaises(ValueError):
                parse({**payload, **args}, False, tok, 3)
        msg = dict(role="user", content="hello")

        def chat(messages):
            return parse(dict(model=MODEL, messages=messages), True, tok, 32)

        chat([msg])
        self.assertEqual(
            tok.encode.call_args.args[0],
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        for bad in [
            [],
            [msg, msg],
            [{}],
            [dict(msg, role="system")],
            [dict(msg, content="<|im_end|>")],
        ]:
            with self.assertRaises(ValueError):
                chat(bad)

    def test_vector_history_options(self):
        from conversion import serve_qwen35 as service

        programs = {0: Mock(constants={service.TABLE: Mock(shape=(248320, 1024))})}
        tokenizer = Mock()
        tokenizer.Tokenizer.from_file.return_value.token_to_id.side_effect = {
            "<|im_end|>": 248046,
            "<|endoftext|>": 248044,
        }.__getitem__
        with (
            patch.dict("sys.modules", tokenizers=tokenizer),
            patch.object(service, "load", return_value=programs),
            patch.object(service, "parallel_attention", return_value=programs),
            patch.object(service, "ThreadingHTTPServer"),
            patch.object(service, "TextModel") as model,
        ):
            for vp in (False, True):
                service.build("model", "tokenizer", [0], 0, vp_history=vp)
                for key in (
                    "linked",
                    "history",
                    "batched_history",
                    "half_history",
                    "vp_history",
                ):
                    self.assertIs(model.call_args.kwargs[key], vp)
                self.assertFalse(model.call_args.kwargs["vp_update"])
            service.build("model", "tokenizer", [0], 0, vp_attention=True)
            self.assertTrue(model.call_args.kwargs["vp_attention"])
            self.assertTrue(model.call_args.kwargs["vp_history"])
            self.assertFalse(model.call_args.kwargs["vp_update"])
            service.build("model", "tokenizer", [0], 0, vp_update=True)
            for key in (
                "vp_update",
                "vp_history",
                "half_history",
                "batched_history",
                "linked",
            ):
                self.assertTrue(model.call_args.kwargs[key])

            service.build("model", "tokenizer", [0], 0, early_vp=True)
            for key in ("vp_history", "vp_attention", "vp_update", "early_vp"):
                self.assertTrue(model.call_args.kwargs[key])

            service.build("model", "tokenizer", [0], 0, ring_conv=True)
            self.assertTrue(model.call_args.kwargs["linked"])
            self.assertTrue(model.call_args.kwargs["ring_conv"])

    def test_worker_failure(self):
        worker = Worker.__new__(Worker)
        worker.device = 1
        worker.device_greedy = False
        worker.cache = Mock()
        worker.model = Mock()
        worker.model.forward.return_value = [float("nan")]
        pool = Pool([worker])
        with self.assertRaises(RuntimeError):
            with pool.acquire([1]) as w:
                w.complete([1], 1)
        self.assertFalse(pool.active)
        with self.assertRaises(BlockingIOError):
            with pool.acquire([1]):
                self.fail("Retired worker")

    def test_pool(self):
        a, b = Mock(device=0), Mock(device=1)
        a.cache.match.return_value = 0
        b.cache.match.return_value = 2
        pool = Pool([a, b])
        with pool.acquire([1, 2, 3]) as first:
            self.assertIs(first, b)
            with pool.acquire([1, 2, 3]) as second:
                self.assertIs(second, a)
                with self.assertRaises(BlockingIOError):
                    with pool.acquire([1]):
                        self.fail("Overbooked")
        self.assertEqual(pool.active, {0, 1})

    def test_live_records(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m68/sathex.jsonl"
        )
        rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual([s["cached_tokens"] for s in r["samples"]], [0, 0, 21])
            self.assertEqual(
                [s["text"] for s in r["samples"]], [" Paris.\n", "北京", "北京"]
            )
            self.assertEqual(
                [s["token_ids"] for s in r["samples"]],
                [[11751, 13, 198], [98116, 248046], [98116, 248046]],
            )
