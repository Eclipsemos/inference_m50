"""Check replay bounds and avoid replaying stateful convolution."""

import unittest
from conversion.profile_linked import replay, GROUPS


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

    def test_invalid(self):
        for items, labels in (
            ([], []),
            ([1], ["head"]),
            ([1], ["tower", "head"]),
            ([1] * 2049, ["tower"] * 2049),
        ):
            with self.assertRaises(ValueError):
                replay(items, labels, "main")
