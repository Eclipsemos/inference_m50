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
                        first=41,
                        last=41,
                        heads=[0],
                        first_bytes=2,
                        bytes=2,
                        unused=0,
                        first_regions={"packed": 2},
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
            diff,
            dict(
                first=22,
                last=129,
                heads=[15],
                first_bytes=2,
                bytes=4,
                unused=1,
                first_regions={"key": 1, "decay": 1},
            ),
        )
        self.assertEqual(locate("state", [132096 + 256 * 13], 146)["first"], 13)

    def test_ring(self):
        self.assertEqual(locate("history", [0, 16, 32], 146)["first"], 143)
        self.assertEqual(locate("history", [0, 16, 32], 1)["unused"], 2)

    def test_first_regions_only_include_valid_bytes_at_earliest_position(self):
        for name, offsets, expected in (
            (
                "state",
                [65536, 131072, 132096, 256],
                {"delta": 1, "decay": 1, "mirror": 1},
            ),
            (
                "history",
                [0, 24576, 49152, 49153, 16],
                {"query": 1, "key": 1, "value": 2},
            ),
            ("keys", [0, 262144, 2048], {"fp32": 1, "packed": 1}),
        ):
            self.assertEqual(locate(name, offsets, 2)["first_regions"], expected)
        self.assertNotIn("first_regions", locate("history", [32], 1))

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
        self.assertEqual(rows[0]["changes"], rows[2]["changes"])
        self.assertEqual(rows[1]["changes"], {})
        self.assertEqual(rows[2]["changes"]["layers.3.keys"]["first"], 0)

    def test_prefill_drift_with_identical_final_cache(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from hashlib import sha256
        import numpy as np
        from conversion import verify_cache_replay as verify

        model = MagicMock(capacity=256)
        model.next_token.return_value = 3
        key = "layers.0.history"
        model.session.variants = [SimpleNamespace(plan={"cache": [key]})]
        model.session.state = {key: SimpleNamespace(info=SimpleNamespace(size=48))}
        model.ring_conv = True
        model.position = 1
        blank = np.zeros(48, "u1")
        changed = blank.copy()
        changed[0] = 1
        ref = dict(ids=[1, 2], tokens=[3], state={"history": sha256(blank).hexdigest()})
        with (
            patch.object(
                verify,
                "snapshot",
                side_effect=[{key: v} for v in (blank, blank, changed, blank)],
            ),
            redirect_stdout(StringIO()),
        ):
            rows = verify.replay(model, ref, 2, check_prefill=True)["records"]
        self.assertEqual(rows[0]["prefill_changes_vs_first"], {})
        self.assertNotEqual(rows[0]["prefill_state"], rows[1]["prefill_state"])
        self.assertEqual(
            rows[1]["prefill_changes_vs_first"][key]["first_regions"], {"query": 1}
        )
        self.assertEqual(rows[1]["changes"], {})
        self.assertTrue(rows[1]["match"])
        self.assertTrue(verify.failed({"records": rows}))
        self.assertFalse(verify.failed({"records": rows[:1]}))

    def test_digest_from_capture_matches_device_read(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import numpy as np
        from conversion.verify_fused import state_digests

        key = "layers.0.history"
        values = np.arange(96, dtype=np.uint8)
        model = MagicMock(position=2, ring_conv=True)
        model.session.variants = [SimpleNamespace(plan={"cache": [key]})]
        tensor = model.session.state[key]
        tensor.info.size = values.size
        copy = tensor.buffer().copy_to_host
        copy.side_effect = lambda buf: np.copyto(buf, values)
        expected = state_digests(model)
        self.assertEqual(state_digests(model, captured={key: values}), expected)
        with self.assertRaises(ValueError):
            state_digests(model, captured={key: values[:-1]})
        copy.assert_called_once()

    def test_reference_formats(self):
        from conversion.verify_cache_replay import select_reference

        control = dict(
            variant=0,
            round=0,
            ids=[1, 2],
            tokens=[3, 4],
            seconds=[1, 1],
            state=dict.fromkeys(("history", "state", "keys", "values"), "digest"),
        )
        board = dict(modes=[0, 2], results=[dict(control, variant=1), control])
        self.assertIs(select_reference(board, 0), control)
        self.assertIs(select_reference({"pairs": [{"original": control}]}, 0), control)
        with self.assertRaises(ValueError):
            select_reference(board, 1)
        board["results"][0]["tokens"] = [3, 5]
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            select_reference(board, 0)
