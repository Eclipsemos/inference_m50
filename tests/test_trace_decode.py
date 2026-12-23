"""Check fixed-history replay without requiring a device."""

from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

from conversion.compare_m50 import PROMPTS
from conversion.trace_decode import replay_gguf


def reference():
    return dict(
        device=0,
        ids=PROMPTS[0],
        runs=[
            dict(
                first=42,
                samples=[
                    dict(position=i + 5, token=i, node="/dev/xh2a_ipu0")
                    for i in range(63)
                ],
            )
            for _ in range(2)
        ],
    )


class TraceTests(unittest.TestCase):
    def test_early_vp_and_ring(self):
        from conversion.trace_decode import run

        with (
            patch("conversion.trace_decode.load"),
            patch("conversion.trace_decode.parallel_attention"),
            patch("conversion.trace_decode.TextModel") as model,
            patch(
                "conversion.trace_decode.trace",
                return_value=dict(node="/dev/xh2a_ipu0", token=9),
            ),
        ):
            model.return_value.next_token.return_value = 42
            result = run(Path("test.xh2"), 0, early_vp=True, ring_conv=True)
        for name in (
            "batched_history",
            "half_history",
            "vp_history",
            "vp_update",
            "vp_attention",
            "early_vp",
            "ring_conv",
        ):
            self.assertIs(model.call_args.kwargs[name], True)
            self.assertIs(result[name], True)

    def test_replay_inputs(self):
        with (
            patch("inference.engine.QwenEngine") as engine,
            patch("inference.houmo_gguf.HoumoGGUF"),
            patch("conversion.trace_decode._measure") as measure,
        ):
            e = engine.return_value
            e.context = 256
            e._prompt.return_value = (np.array([1.0], np.float16), None)
            e.decode_frame.step.return_value = np.array([1.0, 2.0], np.float16)
            measure.side_effect = lambda step, pos, n, size: dict(
                token=step(), node="/dev/xh2a_ipu0"
            )
            result = replay_gguf(Path("test.gguf"), 0, reference())
            self.assertEqual(e._prompt.call_count, 2)
            self.assertEqual(
                [call.args for call in e.decode_frame.step.call_args_list],
                list(zip([42, *range(62)], range(5, 68))) * 2,
            )
            self.assertTrue(
                all(call.args[2:] == (1, 496640) for call in measure.call_args_list)
            )
            self.assertTrue(result["teacher_forcing"])
            for run in result["runs"]:
                self.assertEqual(run["first"], 0)
                self.assertEqual([r["token"] for r in run["samples"]], [1] * 63)
                self.assertEqual([r["input"] for r in run["samples"]], [42, *range(62)])

    def test_reject_bad_trace(self):
        for field, value in (
            ("node", "wrong"),
            ("position", 10),
            ("token", -1),
            ("token", 42),
        ):
            src = reference()
            src["runs"][1]["samples"][0][field] = value
            with self.assertRaises(ValueError):
                replay_gguf(Path("unused"), 0, src)
