import unittest
from conversion.compare_decode_rounds import audit


def trace():
    return dict(
        modes=[0, 12],
        results=[
            dict(
                round=r,
                variant=i,
                ids=[42],
                tokens=[1, 2, 3],
                seconds=[100 * i + 1, 1, 2 - i],
                state=dict(keys="k", values="v", state="s", history="h"),
                match=True,
                cache=True,
            )
            for r in range(2)
            for i in (1, 0)
        ],
    )


class DecodeRoundsTests(unittest.TestCase):
    def test_both_plans_can_agree_and_drift(self):
        def paired():
            a, b, c, d = trace()["results"]
            return dict(
                n=3,
                pairs=[dict(original=b, scheduled=a), dict(original=d, scheduled=c)],
            )

        d = paired()
        for sample in d["pairs"][1].values():
            sample["state"]["keys"] = "drift"
        result = audit(d, paired())
        self.assertEqual(result["clean_rounds"], 1)
        self.assertEqual([f["mode"] for f in result["failures"]], [0, 1])
        self.assertEqual(result["clean_stats"][1]["tokens_per_second"], 1)
        with self.assertRaises(ValueError):
            audit(paired(), d)
        d["pairs"][0]["scheduled"]["ids"] = [43]
        with self.assertRaises(ValueError):
            audit(d, paired())
        with self.assertRaises(ValueError):
            audit(dict(paired(), n=4), paired())

    def test_control_drift_removes_entire_round(self):
        d = trace()
        d["results"][1]["state"]["keys"] = "different"
        d["results"][1]["seconds"][-1] = 100
        result = audit(d, trace())
        self.assertEqual(result["clean_rounds"], 1)
        self.assertEqual(
            result["failures"],
            [dict(round=0, mode=0, ids=[42], changed=["keys"], first_token=None)],
        )
        a, b = result["clean_stats"]
        self.assertEqual(a["tokens_per_second"], 2 / 3)
        self.assertEqual(
            b, dict(mode=12, tokens_per_second=1, wins=1, median_saved_us=500000)
        )

    def test_all_invalid_no_speed(self):
        d = trace()
        d["results"][0]["tokens"][2] = 9
        d["results"][3]["state"]["values"] = "other"
        result = audit(d, trace())
        self.assertEqual(result["clean_stats"], [])
        self.assertEqual(result["failures"][0]["first_token"], 3)
        self.assertEqual(result["failures"][0]["mode"], 12)
        with self.assertRaises(ValueError):
            audit(trace(), d)

    def test_reject_bad_pairs(self):
        for change in (
            dict(variant=0),
            dict(variant=-1),
            dict(ids=[7]),
            dict(seconds=[1, 1]),
            dict(seconds=[1, float("nan"), 1]),
            dict(state={}),
        ):
            d = trace()
            d["results"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(d, trace())
        d = trace()
        d["results"].pop()
        with self.assertRaises(ValueError):
            audit(d, trace())
