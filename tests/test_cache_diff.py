import unittest

from conversion.cache_diff import locate


class CacheDiff(unittest.TestCase):
    def test_attention(self):
        for name, offset in (("keys", 297472), ("values", 262226)):
            with self.subTest(name=name):
                result = locate("layers.23." + name, [offset, offset + 1], 146)
                self.assertEqual(
                    result,
                    dict(
                        first=41, last=41, heads=[0], first_bytes=2, bytes=2, unused=0
                    ),
                )
        self.assertEqual(locate("keys", [6144, 2048 * 8], 146)["unused"], 1)

    def test_time_order_not_physical_order(self):
        # Position 12 resides on tile 0, position 9 on tile 5.
        diff = locate(
            "keys", [262144 + 3 * 256, 262144 + 5 * 32768 + 16384 + 2 * 256], 146
        )
        self.assertEqual((diff["first"], diff["last"], diff["heads"]), (9, 12, [1]))
        self.assertEqual(
            locate("values", [262144 + 7 * 32768 + 16384 + 254], 256)["first"], 255
        )

    def test_recurrent(self):
        head = 15 * 544 * 256
        diff = locate(
            "state",
            [
                head + 22 * 256,
                head + 65536 + 32768 + 256 * 12 + 2,
                head + 131072 + 22 * 4,
                132096 + 256 * 14,
            ],
            146,
        )
        self.assertEqual(
            diff, dict(first=22, last=129, heads=[15], first_bytes=2, bytes=4, unused=1)
        )
        self.assertEqual(locate("state", [132096 + 256 * 13], 146)["first"], 13)

    def test_ring(self):
        self.assertEqual(locate("history", [0, 16, 32], 146)["first"], 143)
        self.assertEqual(locate("history", [0, 16, 32], 1)["unused"], 2)

    def test_invalid(self):
        for key, ix, length in (
            ("keys", [-1], 5),
            ("history", [73728], 5),
            ("unknown", [0], 8),
            ("keys", [1], 257),
        ):
            with self.assertRaises(ValueError):
                locate(key, ix, length)


class FixedHistory(unittest.TestCase):
    def test_replay_after_bad_first_round(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import MagicMock, patch

        import numpy as np
        from conversion import verify_cache_replay as verify

        m = MagicMock(capacity=256)
        m.next_token.side_effect = [9, 4, 3, 4, 3, 4]
        ref = dict(ids=[1, 2], tokens=[3, 4], state={"keys": "ok"})
        states = [{}, ref["state"], {}]
        snapshots = [
            {"layers.3.keys": np.array([v], dtype=np.uint8)} for v in [1, 0, 1]
        ]
        with (
            patch.object(verify, "snapshot", side_effect=snapshots),
            patch.object(verify, "state_digests", side_effect=states),
            redirect_stdout(StringIO()),
        ):
            rows = verify.replay(m, ref, 3)["records"]
        self.assertEqual([c.args[0] for c in m.next_token.call_args_list], [2, 3] * 3)
        self.assertEqual(m.reset.call_count, 3)
        self.assertEqual(rows[0]["diff"], [1])
        self.assertIsNone(rows[0]["changes"])
        self.assertEqual(rows[1]["changes"], {})
        self.assertEqual(rows[2]["changes"]["layers.3.keys"]["first"], 0)
