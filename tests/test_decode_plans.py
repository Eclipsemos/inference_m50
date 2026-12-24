"""CPU checks for paired measurements with one set of device addresses."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from conversion.verify_decode_plans import SharedCode, measure


class Buffer:
    def __init__(self, data, ipu=256):
        self.data = data
        self.ipu = ipu
        self.size = len(data)

    def slice(self, start, size):
        assert 0 <= start < start + size <= self.size
        return Buffer(self.data[start : start + size], self.ipu + start)

    def copy_to_host(self, dst):
        np.copyto(dst, self.data)

    def copy_from_host(self, src):
        np.copyto(self.data, src)


class SharedCodeTests(unittest.TestCase):
    def setUp(self):
        self.device = Mock()
        self.device.allocate.side_effect = lambda n: Buffer(np.zeros(n, "u1"), 8192)
        self.binding = (SimpleNamespace(sched=SimpleNamespace(ipu=64)), object())
        self.a = self.plan([1, 2, 3, 4], 128)
        self.b = self.plan([5, 6], 192)

    def plan(self, code, addr):
        part = SimpleNamespace(
            device=self.device,
            workspace=None,
            cycles=None,
            bindings=[self.binding],
            io=Buffer(np.ones(8, "u1"), addr),
            launch=SimpleNamespace(code=Buffer(np.array(code, "u1"))),
        )
        return SimpleNamespace(blobs=[b"test"], parts=[part], launches=[part.launch])

    def test_address_length_and_restore(self):
        shared = SharedCode(self.a, self.b)
        old = self.a.launches
        packets = []
        for index, expected in [(0, [1, 2, 3, 4]), (1, [5, 6]), (0, [1, 2, 3, 4])]:
            with shared.use(index):
                launch = self.a.launches[0]
                packets.append(launch.params.raw)
                self.assertEqual(launch.code.ipu, 8192)
                self.assertEqual(launch.code.size, len(expected))
                self.assertEqual(launch.code.data.tolist(), expected)
            self.assertIs(self.a.launches, old)
        self.device.allocate.assert_called_once_with(4)
        self.assertEqual(len(set(packets)), 1)
        self.assertEqual(old[0].code.data.tolist(), [1, 2, 3, 4])
        with self.assertRaises(RuntimeError), shared.use(1):
            raise RuntimeError("failed sample")
        self.assertIs(self.a.launches, old)

    def test_control_and_rejection(self):
        other = self.plan([1, 2, 3, 4], 384)
        shared = SharedCode(self.a, other)
        with shared.use(1):
            self.assertIs(self.a.launches[0], self.a.parts[0].launch)
        self.device.allocate.assert_not_called()
        for key, value in [
            ("cycles", object()),
            ("workspace", object()),
            ("device", Mock()),
            ("io", Buffer(np.zeros(8, "u1"))),
            ("bindings", [(self.binding[0], object())]),
        ]:
            with (
                self.subTest(key=key),
                patch.object(other.parts[0], key, value),
                self.assertRaises(ValueError),
            ):
                SharedCode(self.a, other)

    def test_pair_comparison_only_changes_pair_streams(self):
        from conversion import verify_decode_plans as vp

        def plan(blobs, modules, **options):
            return SimpleNamespace(
                blobs=blobs,
                modules=modules,
                options=options,
                parts=[
                    SimpleNamespace(
                        pair_streams={4, 0} if options["stream_pairs"] else set()
                    )
                ],
            )

        def bind(session, *, linker, **options):
            return SimpleNamespace(linked=linker([], [], **options))

        with (
            patch.object(vp, "load"),
            patch.object(vp, "parallel_attention"),
            patch.object(vp, "TextModel", return_value=Mock(capacity=256)),
            patch.object(vp, "ProfilePlan", side_effect=plan),
            patch.object(vp, "Greedy", side_effect=bind),
            patch.object(vp, "measure", return_value=dict(shared_slots=1)) as test,
        ):
            result = vp.benchmark(None, 0, 2, 8, False, pair_streams=True)
        self.assertEqual(result["starts"], [[0, 4]])
        model, candidate, _, _ = test.call_args.args
        self.assertFalse(model.greedy.linked.options["stream_pairs"])
        self.assertEqual(
            candidate.options,
            dict(model.greedy.linked.options, stream_pairs=True, share_selection=False),
        )

    def test_contiguous_reads_switch_the_live_decoder(self):
        from conversion import verify_decode_plans as vp

        production = SimpleNamespace(
            blobs=[], modules=[], options=dict(compact_mlp=True, trim_mlp=True)
        )
        baseline = Mock()
        with (
            patch.object(vp, "load"),
            patch.object(vp, "parallel_attention"),
            patch.object(vp, "TextModel", return_value=Mock(capacity=256)) as build,
            patch.object(vp, "ProfilePlan", return_value=baseline) as plan,
            patch.object(vp, "Greedy", return_value=SimpleNamespace(linked=production)),
            patch.object(vp, "measure", return_value=dict(shared_slots=5)) as test,
        ):
            vp.benchmark(None, 0, 2, 8, False, compact_mlp=True)
        self.assertTrue(build.call_args.kwargs["scaled_linear"])
        plan.assert_called_once_with([], [], compact_mlp=False, trim_mlp=True)
        model, candidate, _, _ = test.call_args.args
        self.assertIs(model.greedy.linked, baseline)
        self.assertIs(candidate, production)

    def test_alternating_reads_keep_the_original_bindings(self):
        from conversion import verify_decode_plans as vp

        base = SimpleNamespace(blobs=[], modules=[], options={"compact_mlp": True})
        with (
            patch.object(vp, "load"),
            patch.object(vp, "parallel_attention"),
            patch.object(vp, "TextModel", return_value=Mock(capacity=256)) as build,
            patch.object(vp, "ProfilePlan") as plan,
            patch.object(vp, "Greedy", return_value=SimpleNamespace(linked=base)),
            patch.object(vp, "measure", return_value=dict(shared_slots=6)) as test,
        ):
            vp.benchmark(None, 0, 2, 8, False, alternate_reads=True)
            self.assertTrue(build.call_args.kwargs["scaled_linear"])
            plan.assert_called_once_with([], [], compact_mlp=True, alternate_reads=True)
            model, candidate, _, _ = test.call_args.args
            self.assertIs(model.greedy.linked, base)
            self.assertIs(candidate, plan.return_value)
            self.assertEqual(base.options, {"compact_mlp": True})
            base.options.clear()
            with self.assertRaisesRegex(ValueError, "compact MLP"):
                vp.benchmark(None, 0, 2, 8, False, alternate_reads=True)

    def test_merge_vocab_compares_only_the_last_segment(self):
        from conversion import verify_decode_plans as vp

        base = SimpleNamespace(blobs=[], modules=[], options={"alternate_reads": True})
        tail = SimpleNamespace(vocab_pairs=(6, 16, 26, 36, 46, 56))
        candidate = SimpleNamespace(parts=[SimpleNamespace(vocab_pairs=()), tail])
        with (
            patch.object(vp, "load"),
            patch.object(vp, "parallel_attention"),
            patch.object(vp, "TextModel", return_value=Mock(capacity=256)) as build,
            patch.object(vp, "ProfilePlan", return_value=candidate) as plan,
            patch.object(
                vp, "Greedy", return_value=SimpleNamespace(linked=base)
            ) as bind,
            patch.object(vp, "measure", return_value=dict(shared_slots=1)) as test,
        ):
            result = vp.benchmark(None, 0, 2, 8, False, merge_vocab=True)
            self.assertTrue(build.call_args.kwargs["scaled_linear"])
            self.assertTrue(bind.call_args.kwargs["alternate_reads"])
            plan.assert_called_once_with([], [], alternate_reads=True, merge_vocab=True)
            self.assertEqual(result["starts"], [(), tail.vocab_pairs])
            self.assertIs(test.call_args.args[1], candidate)
            tail.vocab_pairs = ()
            with self.assertRaisesRegex(ValueError, "six pairs"):
                vp.benchmark(None, 0, 2, 8, False, merge_vocab=True)

    def test_alternate_and_check_results(self):
        model = SimpleNamespace(greedy=SimpleNamespace(linked=self.a))
        result = dict(seconds=[1, 0.5], tokens=[1, 2], state={"a": 1})
        with (
            patch("conversion.verify_decode_plans.sample", return_value=result),
            patch("builtins.print"),
        ):
            report = measure(model, self.b, 2, 2)
        self.assertEqual([p["first"] for p in report["pairs"]], [0, 1, 1, 0])
        for changed, reason in [
            (dict(tokens=[1, 3]), "first differing token 2"),
            (dict(tokens=[1]), "first differing token 2"),
            (dict(state={"a": 2}), "changed state a"),
            (dict(state={"keys": 2}), "changed state a, keys"),
        ]:
            with (
                patch(
                    "conversion.verify_decode_plans.sample",
                    side_effect=[result, result | changed],
                ),
                self.assertRaisesRegex(ValueError, "original vs scheduled.*" + reason),
            ):
                measure(model, self.b, 2, 2)

    def test_timeout_identifies_plan_and_restores_launches(self):
        model = SimpleNamespace(greedy=SimpleNamespace(linked=self.a), position=77)
        original = self.a.launches
        for n, name in enumerate(("original", "scheduled")):
            failure = TimeoutError("driver timeout")
            with (
                patch(
                    "conversion.verify_decode_plans.sample",
                    side_effect=[{}] * n + [failure],
                ),
                self.assertRaisesRegex(
                    TimeoutError, f"round 0, prompt 0, {name}, model position 77"
                ) as error,
            ):
                measure(model, self.b, 2, 2)
            self.assertIs(error.exception.__cause__, failure)
            self.assertIs(self.a.launches, original)

    def test_detect_drift_even_if_both_plans_agree(self):
        model = SimpleNamespace(greedy=SimpleNamespace(linked=self.a))
        result = dict(seconds=[1, 0.5], tokens=[1, 2], state={"history": 1})
        changed = result | dict(state={"history": 2})
        with (
            patch(
                "conversion.verify_decode_plans.sample",
                side_effect=[result] * 4 + [changed] * 2,
            ),
            patch("builtins.print"),
            self.assertRaisesRegex(
                ValueError,
                "round 1, prompt 0 .*original vs round 0.*changed state history",
            ),
        ):
            measure(model, self.b, 2, 2)
