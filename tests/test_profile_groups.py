import unittest

from conversion.profile_groups import estimates, ranges


class ProfileGroupsTest(unittest.TestCase):
    def test_stream_precedes_pair_across_segments(self):
        groups = list(ranges(10, 7, {0: 4}, {10, 12, 15}))
        self.assertEqual(groups, [slice(10, 14), slice(14, 15), slice(15, 17)])

    def test_reject_invalid_width(self):
        for size in (0, 3):
            with self.assertRaises(ValueError):
                list(ranges(5, 2, {0: size}, set()))

    def test_subtract_per_group_and_keep_negative(self):
        data = dict(
            labels=["a", "b", "a"],
            split=dict(
                times=[
                    dict(costs=[10, 1, 3], empty=[4, 6]),
                    dict(costs=[14, 3, 5], empty=[3, 7]),
                ]
            ),
        )
        self.assertEqual(estimates(data), (5, {"a": 6, "b": -3}))
