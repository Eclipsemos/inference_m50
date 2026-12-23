import unittest

from conversion.compare_cycles import compare


def trace():
    return {
        "original": dict(
            ids=[6, 7], tokens=[1, 2, 3, 4], state="abc", seconds=[2, 1, 0.05, 0.15]
        ),
        "profile": dict(
            tokens=[1, 2, 3, 4],
            state="abc",
            times=[
                {"cycles": [1, 0, 3, 5]},
                {"cycles": [1, 0, 3, 5]},
                {"cycles": [1, 0, 5, 10]},
                {"cycles": [2, 0, 8, 11]},
            ],
        ),
        "labels": [
            ["m64_te_rows_2048", "layers.0.qkv.te0_0"],
            ["m64_te_rows_2048", "layers.0.gate.te0_0"],
            ["m64_te_rows_2048", "logits.0"],
            ["select", "token"],
        ],
    }


class CompareCyclesTests(unittest.TestCase):
    def test_skip_warmup_and_account_for_changes(self):
        b = trace()
        b["profile"]["times"][2]["cycles"] = [1, 0, 3, 9]
        b["profile"]["tokens"][-1] = b["original"]["tokens"][-1] = 5
        r = compare(trace(), b)
        self.assertEqual((r["first_position"], r["last_position"]), (3, 4))
        self.assertEqual(r["before"]["tokens_per_second"], 10)
        self.assertEqual(r["before"]["cycles_per_step"], 9)
        self.assertEqual(r["cycles_saved_per_step"], {"projection": 1, "vocab": -0.5})
        self.assertEqual(compare(trace(), b, 3)["after"]["cycles_per_step"], 8)

    def test_reject_mismatches(self):
        for stop in (1, 2, 5):
            with self.assertRaises(ValueError):
                compare(trace(), trace(), stop)
        for k, v in (
            ("ids", [7, 6]),
            ("tokens", [1, 1, 3, 4]),
            ("state", "bad"),
            ("seconds", [1]),
        ):
            b = trace()
            b["original"][k] = v
            if k == "tokens":
                b["profile"][k] = v
            with self.assertRaises(ValueError):
                compare(trace(), b)
