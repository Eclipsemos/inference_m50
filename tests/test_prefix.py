import json
from pathlib import Path
import unittest
from unittest.mock import Mock
import numpy as np

from conversion.qwen35_cache import PrefixCache


class Prefix(unittest.TestCase):
    def setUp(self):
        model = self.model = Mock(position=0, capacity=12)
        tensor = Mock()
        tensor.info.size = 1
        model.session.variants = {0: Mock(plan={"cache": ["state"]})}
        model.session.state = {"state": tensor}
        self.saved = np.zeros(1, np.uint8)
        self.buf = tensor.buffer.return_value
        self.buf.copy_to_host.side_effect = lambda out: np.copyto(out, self.saved)
        self.buf.copy_from_host.side_effect = lambda src: np.copyto(self.saved, src)

        def prefill(ids):
            self.saved[0] += sum(ids)
            model.position += len(ids)

        def reset():
            self.saved.fill(0)
            model.position = 0

        model.prefill.side_effect = prefill
        model.reset.side_effect = reset
        self.cache = PrefixCache(model, 2)

    def test_longest_and_eviction(self):
        for ids, hit in [
            ([1, 2], 0),
            ([1, 2, 3], 1),
            ([1, 2, 4], 2),
            ([1, 5], 1),
            ([9, 1], 0),
            ([1, 2, 3], 1),
            ([1], 0),
        ]:
            self.saved[0] = 97
            self.assertEqual(self.cache.prepare(ids, 1), hit)
            self.assertEqual(self.saved[0], sum(ids[:-1]))
            self.assertEqual(self.model.position, len(ids) - 1)
        self.cache.clear()
        self.assertEqual(self.cache.prepare([1, 2, 3], 1), 0)

    def test_invalid(self):
        for ids, n in [([], 1), ([True], 1), ([-1], 1), ([0], 0), ([2, 3], 12)]:
            with self.assertRaises(ValueError):
                self.cache.prepare(ids, n)
        self.model.reset.assert_not_called()
        for k in [-1, True, 17]:
            with self.assertRaises(ValueError):
                PrefixCache(self.model, k)
        disabled = PrefixCache(self.model, 0)
        for _ in range(2):
            self.assertEqual(disabled.prepare([1, 3], 1), 0)
        self.buf.copy_to_host.assert_not_called()

    def test_failed_snapshot(self):
        self.cache.prepare([1, 2], 1)
        self.buf.copy_to_host.side_effect = OSError()
        with self.assertRaises(OSError):
            self.cache.prepare([2, 3], 1)
        self.assertEqual(self.cache.prepare([1, 3], 1), 1)
        self.assertEqual(self.saved[0], 1)

    def test_devices(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "conversion/baselines/m67/sathex.jsonl"
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["device"] for r in rows], [0, 1])
        for r in rows:
            self.assertEqual(r["free_before"], r["free_after"])
            a, b, c, d, e = r["samples"]
            self.assertEqual([s["reused"] for s in r["samples"]], [0, 4, 4, 0, 0])
            self.assertEqual(a["generated"], [11751, 13, 198])
            self.assertEqual(d["generated"], [101857, 97035, 10992])
            self.assertEqual(c["scores"], a["scores"][1:])
            for item in (b, c, e):
                self.assertEqual(item["states"], a["states"])
            for item in (b, e):
                self.assertEqual(item["scores"], a["scores"])
            self.assertEqual(a["scores"], rows[0]["samples"][0]["scores"])
