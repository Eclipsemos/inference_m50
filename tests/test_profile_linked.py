"""Check replay bounds and avoid replaying stateful convolution."""

import unittest
from conversion.profile_linked import replay, GROUPS, expand_groups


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
            out, pairs, streams = expand_groups(items, labels, {1, 4}, {}, (group,), 2)
            self.assertEqual("".join(out), expected)
            self.assertEqual(pairs, starts)
            self.assertFalse(streams)
        for starts in ({-1}, {7}, {0}, {1, 2}):
            with self.assertRaises(ValueError):
                expand_groups(items, labels, starts, {}, ("tower",), 2)
        with self.assertRaises(ValueError):
            expand_groups(items * 256, labels * 256, set(), {}, ("tower",), 4)

    def test_complete_streams(self):
        items = list("abcdefghij")
        labels = ["tower"] * 6 + ["head"] * 4
        out, pairs, streams = expand_groups(
            items, labels, {4}, {0: 4, 6: 4}, ("tower",), 1
        )
        self.assertEqual("".join(out), "abcdabcdefefghij")
        self.assertEqual(pairs, {8, 10})
        self.assertEqual(streams, {0: 4, 4: 4, 12: 4})
        for bad in [{0: 8}, {4: 2}, {0: 4, 2: 2}, {7: 4}, {0: 3}, {5: 2}]:
            with self.assertRaises(ValueError):
                expand_groups(items, labels, {4}, bad, ("tower",), 1)

    def test_vp_profile(self):
        import json
        from pathlib import Path
        from statistics import median

        root = Path(__file__).resolve().parents[1] / "conversion/baselines/m164"
        for name, start in (("short", 20), ("long", 128)):
            r = json.loads((root / f"{name}.jsonl").read_text())
            self.assertTrue(r["vp_history"])
            self.assertEqual(r["positions"], list(range(start, start + 16)))
            self.assertEqual(r["free_before"], r["free_after"])
            self.assertEqual(r["pairs"], 78)
            self.assertEqual(sum(r["segments"]), 747)
            self.assertEqual(sum(len(segment) for segment in r["streams"]), 63)
            self.assertEqual(r["counts"]["mlp_pack"], 24)
            self.assertEqual(r["counts"]["gate_pack"], 24)
            self.assertEqual(r["counts"]["scale_pack"], 48)
            names = {g["group"] for g in r["groups"]}
            self.assertTrue({"main", "vocabulary", "attention", "history"} <= names)
            for g in r["groups"]:
                self.assertEqual(len(g["repeated"]), 16)
                delta = [
                    (t - (a + b) / 2) / g["extra"]
                    for t, a, b in zip(
                        g["repeated"], g["baseline"], g["after"], strict=True
                    )
                ]
                self.assertEqual(median(delta), g["median_ns"])

    def test_invalid(self):
        for items, labels in (
            ([], []),
            ([1], ["head"]),
            ([1], ["tower", "head"]),
            ([1] * 2049, ["tower"] * 2049),
        ):
            with self.assertRaises(ValueError):
                replay(items, labels, "main")
