"""Offline checks for the linked XH2 decode image."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from conversion import xh2_link as xl
from conversion.qwen35_kernels import lookup
from conversion.qwen35_tiles import product
from conversion.pointwise import build_pointwise
from inference.xh2_isa import decode


class LinkTests(unittest.TestCase):
    def test_relocation(self):
        single = lookup(128, 1024)
        te = product(512)
        image = xl.link([single, te, single])
        a = len(xl.link([single]))
        b = len(xl.link([te]))
        self.assertEqual(len(image), 2 * a + b)
        self.assertEqual(image[a + 28 : a + 92], xl._section(te)[1].tobytes()[12:76])
        for begin, end, data in [(0, a, single), (a, a + b, te)]:
            self.assertEqual(begin % 8, 0)
            original = np.frombuffer(xl.link([data]), "<u4")
            exits = np.flatnonzero(original == xl._EXIT)
            self.assertEqual(len(exits), 32)
            actual = np.frombuffer(image[begin:end], "<u4")
            for pos in exits:
                ins = decode(int(actual[pos]))
                self.assertEqual((ins.op, ins.rd), ("jal", 0))
                self.assertEqual(begin + 4 * pos + ins.imm, end)
        self.assertEqual(np.count_nonzero(np.frombuffer(image, "<u4") == xl._EXIT), 32)

    def test_dual_projection(self):
        from conversion.qwen35_layout import product as formatted

        def mod(a, b, y):
            m = Mock(inputs=("a", "b"), generated_te=True)

            def t(start):
                x = Mock()
                x.buffer.return_value.ipu = start
                x.info.size = 64
                return x

            m.get_dev_input.side_effect = {"a": t(a), "b": t(b)}.__getitem__
            m.get_dev_output.return_value = t(y)
            return m

        a = mod(0, 64, 128)
        b = mod(0, 192, 256)
        d = formatted(1024, resident=True, strided=True, burst=True)
        self.assertEqual(list(xl.find_pairs([d] * 4, [a, b, a, b])), [0, 2])
        for m in (a, mod(128, 192, 256), mod(0, 192, 160), mod(0, 192, 32)):
            self.assertEqual(xl.find_pairs([d, d], [a, m]), {})
        self.assertIsNone(xl._split_code(formatted(1024)))
        self.assertIsNone(
            xl._split_code(formatted(2048, resident=True, strided=True, burst=True))
        )
        pairs = xl.find_pairs([d, d], [a, b])
        image = xl.link([d, d], pairs=pairs)
        w = np.frombuffer(image, "<u4")
        self.assertEqual([decode(int(v)).rd for v in w[3:7]], [31, 31, 31, 6])
        self.assertEqual(np.count_nonzero(w == xl._EXIT), 32)
        self.assertLess(len(image), len(xl.link([d, d])))

    def test_large_table(self):
        op = lookup(128, 1024)
        stride = len(xl.link([op]))
        image = xl.link([op] * 514)
        for i in (0, 255, 256, 511, 512, 513):
            w = np.frombuffer(image, "<u4", 7, offset=i * stride)
            self.assertEqual(decode(int(w[3])).imm + decode(int(w[5])).imm, 8 * i)

    def test_invalid(self):
        for blobs in [
            [],
            [b""] * 4097,
            [build_pointwise("add", (1, 32), threaded=True)],
        ]:
            with self.assertRaises(ValueError):
                xl.link(blobs)

    def test_prefix_selection(self):
        from conversion.block import Pipeline

        pipe = Pipeline([], None, {}, {})
        pipe.modules = [Mock(), Mock(), Mock()]
        pipe.linked = Mock()
        prefix = Mock()
        pipe.prefixes[2] = prefix
        pipe.run({}, skip_tail=2)
        prefix.run.assert_called_once_with()
        pipe.linked.run.assert_not_called()
        pipe.run({})
        pipe.linked.run.assert_called_once_with()
        pipe.run({}, skip_tail=1)
        pipe.modules[0].run.assert_called_once_with(sync=True)
        pipe.modules[2].run.assert_not_called()
        with self.assertRaises(ValueError):
            pipe.run({}, skip_tail=3)

    def test_chunk_inputs(self):
        from conversion.qwen35_prefill import Prefill

        chunk = Prefill.__new__(Prefill)
        chunk.chunk = 4
        chunk.linked = Mock()
        mod = Mock()
        chunk.feeds = {("position", 3): (mod, "position")}
        chunk.run([{"position": i} for i in range(4)])
        mod.set_input.assert_called_once_with("position", 3)
        chunk.linked.run.assert_called_once_with()
        with self.assertRaises(ValueError):
            chunk.run([])
        chunk.linked.run.assert_called_once_with()

    def test_rebinding(self):
        plan = xl.Linked.__new__(xl.Linked)
        plan.device = Mock()
        mod = SimpleNamespace(
            sync=Mock(), io=object(), manager=SimpleNamespace(workspace=None)
        )
        plan.bindings = [(mod, mod.io)]
        plan.workspace = None
        plan.launch = object()
        plan.run()
        plan.device.submit_prepared.assert_called_once_with([plan.launch])
        mod.manager.workspace = object()
        with self.assertRaises(ValueError):
            plan.run()
        mod.manager.workspace = None
        mod.io = None
        with self.assertRaises(ValueError):
            plan.run()
        plan.device.submit_prepared.assert_called_once()
