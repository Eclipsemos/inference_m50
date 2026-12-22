"""Check replay bounds and avoid replaying stateful convolution."""

import unittest
from conversion.profile_linked import replay, GROUPS, expand_pairs


class ReplayTests(unittest.TestCase):
    def test_order_and_bound(self):
        labels = ["tower", "qwen35_conv_silu", "head"] * 350
        items = list(range(len(labels)))
        plan, n = replay(items, labels, "main")
        self.assertEqual(n, 8)
        self.assertLessEqual(len(plan), 4096)
        self.assertEqual(plan[:11], [0] * 9 + [1, 2])
        self.assertTrue(
            all("qwen35_conv_silu" not in names for names in GROUPS.values())
        )

    def test_segment_pairs(self):
        items = list("abcdefgh")
        labels = ["x", "tower", "tower", "tower", "head", "head", "state", "x"]
        for group, expected, starts in [
            ("tower", "abcbcbcdddefgh", {1, 3, 5, 10}),
            ("head", "abcdefefefgh", {1, 4, 6, 8}),
            ("x", "aaabcdefghhh", {3, 6}),
        ]:
            out, pairs = expand_pairs(items, labels, {1, 4}, (group,), 2)
            self.assertEqual("".join(out), expected)
            self.assertEqual(pairs, starts)
        for starts in ({-1}, {7}, {0}, {1, 2}):
            with self.assertRaises(ValueError):
                expand_pairs(items, labels, starts, ("tower",), 2)
        with self.assertRaises(ValueError):
            expand_pairs(items * 256, labels * 256, set(), ("tower",), 4)

    def test_invalid(self):
        for items, labels in (
            ([], []),
            ([1], ["head"]),
            ([1], ["tower", "head"]),
            ([1] * 2049, ["tower"] * 2049),
        ):
            with self.assertRaises(ValueError):
                replay(items, labels, "main")
