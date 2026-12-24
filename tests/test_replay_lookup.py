"""Checks for causal four-position lookup replay."""

import unittest
from conversion.replay_lookup import propose, replay, summarize


class LookupTests(unittest.TestCase):
    def test_last_match_and_overlap(self):
        self.assertEqual(propose([1, 2, 7, 1, 2, 9, 1, 2], 2), [9, 1, 2])
        self.assertEqual(propose([3, 4, 3, 4], 2), [3, 4, 3])
        self.assertEqual(propose([5, 5], 1), [5, 5, 5])
        self.assertEqual(propose([5, 5], 2), [])
        with self.assertRaises(ValueError):
            propose([1, 2], 0)

    def test_first_token_is_known(self):
        for k in range(4):
            with self.subTest(accepted=k):
                y = [1, *[2, 3, 4][:k], *([7] * (4 - k))]
                result = replay([1, 2, 3, 4], y, 1)
                self.assertEqual(result["singles"], 3 - k)
                expected = [0] * 4
                expected[k] = 1
                self.assertEqual(result["accepted"], expected)

    def test_no_future_lookahead(self):
        result = replay([1, 2], [3, 4, 5, 6, 3], 1)
        self.assertEqual(result["singles"], 4)
        self.assertEqual(result["accepted"], [0] * 4)

    def test_repeated_runs(self):
        a = dict(ids=[3, 4], tokens=[3, 4, 3, 4, 3])
        b = dict(ids=[3, 4], tokens=[3, 4, 3, 4, 5])
        pair = dict(original=a, scheduled=a)
        self.assertEqual(len(summarize(dict(n=5, pairs=[pair, pair]))), 1)
        for bad in (dict(original=a, scheduled=b), dict(original=b, scheduled=b)):
            with self.assertRaises(ValueError):
                summarize(dict(n=5, pairs=[pair, bad]))
