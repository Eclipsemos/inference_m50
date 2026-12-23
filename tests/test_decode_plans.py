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

    def test_alternate_and_check_results(self):
        model = SimpleNamespace(greedy=SimpleNamespace(linked=self.a))
        result = dict(seconds=[1, 0.5], tokens=[1, 2], state={"a": 1})
        with (
            patch("conversion.verify_decode_plans.sample", return_value=result),
            patch("builtins.print"),
        ):
            report = measure(model, self.b, 2, 2)
        self.assertEqual([p["first"] for p in report["pairs"]], [0, 1, 1, 0])
        for changed in [dict(tokens=[1, 3]), dict(state={"a": 2})]:
            with (
                patch(
                    "conversion.verify_decode_plans.sample",
                    side_effect=[result, result | changed],
                ),
                self.assertRaisesRegex(ValueError, "Decode mismatch"),
            ):
                measure(model, self.b, 2, 2)
