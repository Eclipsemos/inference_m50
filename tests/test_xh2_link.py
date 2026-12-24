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
    def test_cycle_trace(self):
        from conversion.profile_cycles import costs

        for i in (0, 1, 17, 254):
            code = np.frombuffer(xl._cycle_stamp(255, i), "<u4")
            hart, mask, skip, read, table, write = (decode(int(w)) for w in code)
            self.assertEqual(
                (hart.imm, mask.imm, skip.op, skip.imm), (0xCF2, 31, "bne", 16)
            )
            self.assertEqual((read.op, read.imm), ("csrrs", 0xC00))
            self.assertEqual((table.rs1, table.imm), (6, 2040))
            self.assertEqual(
                (write.op, write.rs1, write.rs2, write.imm),
                ("sd", table.rd, read.rd, 8 * i),
            )
        for args in ((0, 0), (256, 0), (4, -1), (4, 4)):
            with self.assertRaises(ValueError):
                xl._cycle_stamp(*args)
        labels = [
            ("m64_te_rows_2048", "layers.0.qkv.te0_0"),
            ("unused", ""),
            ("qwen35_top", "logits.y0"),
            ("qwen35_select", "token"),
        ]
        self.assertEqual(
            costs(labels, [20, 0, 55, 60]), {"m64_te_rows_2048.qkv": 35, "vocab": 5}
        )
        for ticks in ([20, 0, 22], [0, 0, 22, 25], [20, 0, 22, 0], [20, 0, 20, 23]):
            with self.assertRaises(ValueError):
                costs(labels, ticks)

    def test_segmented(self):
        from unittest.mock import patch

        slices = list(xl._segments(1022, {239, 480, 618}))
        self.assertEqual(
            slices,
            [
                slice(0, 241),
                slice(241, 482),
                slice(482, 722),
                slice(722, 962),
                slice(962, 1022),
            ],
        )
        mod = Mock()
        a, b = Mock(pairs=0), Mock(pairs=0)
        with patch.object(xl, "Linked", side_effect=[a, b]) as build:
            plan = xl.Segmented([b"d"] * 241, [mod] * 241)
            self.assertEqual(
                [len(call.args[0]) for call in build.call_args_list], [240, 1]
            )
            self.assertEqual(
                sum(call.kwargs["timeout_us"] for call in build.call_args_list),
                8_000_000,
            )
        b.check.side_effect = ValueError("changed")
        with self.assertRaises(ValueError):
            plan.run()
        a.device.submit_prepared.assert_not_called()
        b.check.side_effect = None
        plan.run()
        a.device.submit_prepared.assert_called_once_with([a.launch, b.launch])
        with self.assertRaises(ValueError):
            xl.Segmented([b"a", b"b"], [mod, Mock()])
        with self.assertRaises(ValueError):
            xl.Segmented([], [])

    def test_stream_segments(self):
        self.assertEqual(
            list(xl._stream_segments(251, {242}, {116: 8, 236: 4})),
            [slice(0, 124), slice(124, 244), slice(244, 251)],
        )
        self.assertEqual(
            list(xl._stream_segments(240, {119}, {})),
            [slice(0, 121), slice(121, 240)],
        )

    def test_buffered_pair_cuts(self):
        segments = [slice(0, 121), slice(121, 241), slice(241, 362)]
        xl._keep_buffered_pairs(segments, {119, 239})
        self.assertEqual(segments, [slice(0, 119), slice(119, 239), slice(239, 362)])
        for width, cut in [(126, 119), (127, 121)]:
            segments = [slice(0, 121), slice(121, 121 + width)]
            xl._keep_buffered_pairs(segments, {119})
            self.assertEqual(segments, [slice(0, cut), slice(cut, 121 + width)])
        # Two consecutive pairs with overlapping tensors are not buffered.
        segments = [slice(0, 121), slice(121, 241)]
        xl._keep_buffered_pairs(segments, {117, 121})
        self.assertEqual(segments, [slice(0, 121), slice(121, 241)])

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
        mods = [a, b, mod(0, 320, 384), mod(0, 448, 512)]
        pairs = xl.find_pairs([d] * 4, mods, staged=True)
        self.assertEqual(xl._pair_streams([d] * 4, mods, pairs), {0})
        for other in (a, mod(128, 320, 384), mod(0, 256, 384), mod(0, 320, 64)):
            self.assertFalse(xl._pair_streams([d] * 4, [a, b, other, mods[3]], pairs))
        for starts in ({2}, {1}, {-1}):
            with self.assertRaises(ValueError):
                xl.link([d] * 4, pairs=pairs, staged=True, pair_streams=starts)
        for n in (4, 6, 8):
            bindings = [mod(0, 64, 128 + 64 * i) for i in range(n)]
            pairs = xl.find_pairs([d] * n, bindings, staged=True)
            starts = xl._pair_streams([d] * n, bindings, pairs)
            self.assertEqual(starts, set(range(0, n - 3, 4)))
            image = xl.link(
                [d] * n,
                pairs=pairs,
                staged=True,
                pair_streams=starts,
                reuse=True,
                indexed=True,
            )
            self.assertEqual(
                np.count_nonzero(np.frombuffer(image, "<u4") == xl._EXIT), 32
            )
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

    def test_projection_streams(self):
        from conversion.qwen35_layout import product as formatted

        def mod(a, b, y):
            def region(start):
                return SimpleNamespace(
                    info=SimpleNamespace(size=64),
                    buffer=lambda: SimpleNamespace(ipu=start),
                )

            return SimpleNamespace(
                inputs=("a", "b"),
                get_dev_input={"a": region(a), "b": region(b)}.__getitem__,
                get_dev_output=lambda k: region(y),
            )

        d = formatted(2048, resident=True, strided=True, burst=True)
        mods = [mod(0, 128 * i + 64, 128 * i + 128) for i in range(14)]
        self.assertEqual(xl.find_streams([d] * 14, mods), {0: 8, 8: 4, 12: 2})
        pre, end = (
            formatted(n, 4, resident=True, strided=True, burst=True)
            for n in (2048, 1536)
        )
        self.assertEqual(xl.find_streams([pre, pre], mods[:2]), {})
        self.assertEqual(xl.find_streams([d, pre], mods[:2], chunk=4), {})
        q = set()
        group = xl._stream_layouts([pre, end, pre, end], mods[:4], quartets=q, chunk=4)
        self.assertEqual(q, {0})
        self.assertEqual(group, [pre] * 4)
        streams = xl.find_streams(group, mods[:4], chunk=4)
        self.assertEqual(streams, {0: 4})
        self.assertTrue(xl.link(group, staged=True, streams=streams, trimmed=q))
        with self.assertRaises(ValueError):
            xl.link([pre, d], staged=True, streams={0: 2})
        for m in (
            mod(64, 256, 320),
            mod(0, 128, 320),
            mod(0, 256, 160),
            mod(0, 256, 64),
        ):
            self.assertEqual(xl.find_streams([d] * 2, [mods[0], m]), {})
        self.assertEqual(xl.find_streams([d, formatted(2048)], mods[:2]), {})
        tail = formatted(1536, resident=True, strided=True, burst=True)
        quartet = [d, tail, d, tail]
        quartets = set()
        self.assertEqual(
            xl._stream_layouts(quartet, mods[:4], quartets=quartets), [d] * 4
        )
        self.assertEqual(quartets, {0})
        self.assertEqual(quartet, [d, tail, d, tail])
        for items in (quartet[:3], quartet[::-1], [d, tail, d, formatted(1536)]):
            self.assertEqual(xl._stream_layouts(items, mods[: len(items)]), items)
        for fourth in (mods[0], mod(64, 448, 512), mod(0, 128, 512)):
            self.assertEqual(xl._stream_layouts(quartet, [*mods[:3], fourth]), quartet)
        for groups in ({0: 3}, {0: 8}, {0: 2, 1: 2}, {-1: 2}):
            with self.assertRaises(ValueError):
                xl.link([d] * 4, staged=True, streams=groups)
        with self.assertRaises(ValueError):
            xl.link([d] * 2, streams={0: 2})
        doublets = set()
        self.assertEqual(
            xl._stream_layouts([d, tail], mods[:2], doublets=doublets), [d, d]
        )
        self.assertEqual(doublets, {0})
        for bad in (mods[0], mod(64, 448, 512), mod(0, 128, 512)):
            self.assertEqual(xl._stream_layouts([d, tail], [mods[0], bad]), [d, tail])
        self.assertTrue(xl.link([d] * 2, staged=True, streams={0: 2}, trimmed={0}))
        with self.assertRaisesRegex(ValueError, "four-projection"):
            xl.link([d] * 8, staged=True, streams={0: 8}, trimmed={0})
        prefix = [lookup(128, 1024)] * 256
        off = len(xl.link(prefix))
        image = xl.link(prefix + [d] * 4, staged=True, streams={256: 4})
        ops = [decode(int(w)) for w in np.frombuffer(image, "<u4", 7, offset=off)]
        self.assertEqual(ops[3].imm + ops[5].imm, 2048)
        self.assertEqual((ops[5].rd, ops[6].rs1, ops[6].imm), (3, 3, 0))

    def test_indexed_dispatch(self):
        import struct
        from conversion.qwen35_layout import product as formatted
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED, RELOCATED
        from inference.xh2_packet import parameters

        def replay(image, count, hart):
            table = IO + 4096
            segments = [
                (PARAM, parameters(SCHED, RELOCATED[3], IO, count)),
                (IO, struct.pack("<Q", table) * count),
                (table, struct.pack("<3Q", *RELOCATED[:3])),
                (BASE, image),
            ]
            accesses = []

            def access(addr, n, write):
                accesses.append((addr, n, write))
                return 0

            events = [
                (pc, k, a, b)
                for pc, k, a, b in walk(image, hart, segments, access=access)
            ]
            return events, accesses

        for width, count in [
            (0, 1),
            (32, 1),
            (512, 1),
            (1024, 1),
            (1536, 1),
            (2048, 1),
            (2048, 4),
            (2048, 8),
        ]:
            blob = (
                formatted(width, resident=True, strided=True, burst=True)
                if width
                else lookup(128, 1024)
            )
            opts = dict(
                staged=True,
                streams={0: count} if count > 1 else {},
                trimmed={0} if count == 4 else set(),
            )
            original, indexed = [
                xl.link([blob] * count, indexed=enabled, **opts)
                for enabled in (False, True)
            ]
            self.assertEqual(len(original), len(indexed))
            self.assertNotEqual(original, indexed)
            for h in range(32):
                self.assertEqual(replay(original, count, h), replay(indexed, count, h))

    def test_only_issuing_lanes_load_staged_operands(self):
        from conversion.qwen35_layout import product as formatted
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED, RELOCATED
        from inference.xh2_packet import parameters

        table = IO + 4096
        for split, chunk in ((False, 1), (True, 1), (False, 4)):
            d = formatted(
                1024 if split else 2048, chunk, resident=True, strided=True, burst=True
            )
            words = xl._split_code(d, staged=True, split=split)
            image = xl._indexed_dispatch(words, projection=True).tobytes()
            self.assertEqual(len(image), words.nbytes)
            for hart in range(32):
                reads = []

                def access(addr, size, write):
                    self.assertFalse(write)
                    self.assertEqual(size, 8)
                    reads.append(addr)
                    return RELOCATED[(addr - table) // 8]

                list(
                    walk(
                        image,
                        hart,
                        [
                            (PARAM, parameters(SCHED, RELOCATED[3], table, 3)),
                            (BASE, image),
                        ],
                        access=access,
                    )
                )
                self.assertEqual(
                    reads, [] if hart % 4 else [table, table + 8, table + 16]
                )

            # A changed projection header must keep its original register loads.
            bad = words.copy()
            bad[6] = 0x13
            np.testing.assert_array_equal(
                xl._indexed_dispatch(bad, projection=True), xl._indexed_dispatch(bad)
            )

    def test_dispatch_signature(self):
        data = lookup(128, 1024, wide=True)
        w = xl._section(data)[1].copy()
        i = int(np.flatnonzero(w == 0x1F2F293)[-1]) + 5
        self.assertIsNot(xl._indexed_dispatch(w), w)
        broken = w.copy()
        broken[i + 3] = 0x13
        self.assertIs(xl._indexed_dispatch(broken), broken)
        for word in (0x13, xl._jump(4)):
            broken = w.copy()
            broken[i + 2] = word
            with self.assertRaisesRegex(ValueError, "Unexpected hart"):
                xl._indexed_dispatch(broken)

    def test_shared_body(self):
        from conversion.qwen35_layout import product as formatted

        d = formatted(1024, resident=True, strided=True, burst=True)
        split = xl._split_code(d)
        for dual in (False, True):
            pairs = {0: split, 2: split} if dual else {}
            items = [d] * (5 if dual else 3)
            st = 56 if dual else 40
            image = xl.link(items, pairs=pairs, reuse=True)
            self.assertLess(len(image), len(xl.link(items, pairs=pairs)))
            words = np.frombuffer(image, "<u4")
            last = xl.link([d])
            self.assertEqual(image[2 * st + 28 : 2 * st + len(last)], last[28:])
            start = 2 * st + len(last) + 4
            for j in range(2):
                i = (j + 1) * st // 4 - 3
                hi, lo = [decode(int(x)) for x in words[i : i + 2]]
                self.assertEqual(
                    (hi.op, hi.rd, lo.op, lo.rd, lo.rs1), ("auipc", 2, "jalr", 2, 2)
                )
                self.assertEqual(i * 4 + hi.imm + lo.imm, start)
                self.assertEqual(decode(int(words[i - 2])).imm, j * 8 * (1 + dual))
            expected = (split if dual else xl._section(d)[1])[3:].copy()
            expected[expected == xl._EXIT] = 0x10067
            self.assertEqual(image[start : start + expected.nbytes], expected.tobytes())
            self.assertEqual(np.count_nonzero(words == xl._EXIT), 32)
        other = product(512)
        for items in ([d, d], [other] * 4):
            self.assertEqual(xl.link(items), xl.link(items, reuse=True))

    def test_call_distances(self):
        for n in (4, 2044, 2048, 4096, 1048576, 67108868):
            a, b = [decode(int(x)) for x in np.frombuffer(xl._call(n), "<u4")]
            self.assertEqual(a.imm + b.imm, n)
        for n in (-4, 0, 2, 1 << 30):
            with self.assertRaises(ValueError):
                xl._call(n)

    def test_staggered_bindings(self):
        ops = [lookup(128, 1024)] * 128
        stride = len(xl.link(ops[:1]))
        image = xl.link(ops, stagger=True)
        self.assertEqual(len(image), stride * 128)
        pointers = [SimpleNamespace(ipu=4096 * (i + 1)) for i in range(128)]
        for count in (1, 63, 64, 65, 70, 71, 120, 127, 128):
            tick = SimpleNamespace(ipu=17)
            table = xl._staggered_table(pointers[:count], tick)
            self.assertEqual(table.nbytes, 2048)
            for i in range(count):
                code = np.frombuffer(image, "<u4", 7, offset=i * stride)
                off = decode(int(code[3])).imm + decode(int(code[5])).imm
                self.assertEqual(off, 512 + 8 * i + (512 if i >= 64 else 0))
                # Include the preceding selection descriptor and every
                # forward displacement of streamed or split-core products.
                for j in range(max(-i, -1), min(8, count - i)):
                    self.assertEqual(table[off // 8 + j], pointers[i + j].ipu)
                trace = np.frombuffer(xl._cycle_stamp(count, i, stagger=True), "<u4")
                self.assertEqual(table[decode(int(trace[4])).imm // 8], tick.ipu)
                self.assertEqual(decode(int(trace[5])).imm, 8 * i)
        self.assertEqual(xl._staggered_table(pointers)[0], 0)
        with self.assertRaises(ValueError):
            xl.link(ops + ops[:1], stagger=True)
        for bad in ([], pointers + pointers[:1]):
            with self.assertRaises(ValueError):
                xl._staggered_table(bad)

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

    def test_cached_bindings(self):
        rt = xl.rt
        mod = rt.Module.__new__(rt.Module)
        mod.manager = SimpleNamespace(workspace=object())
        mod.io = object()
        mod.stream = rt.Stream()
        other = mod.new_binding()
        mod.sync = Mock(wraps=mod.sync)
        plan = xl.Linked.__new__(xl.Linked)
        plan.device = Mock()
        plan.workspace = mod.manager.workspace
        plan.bindings = [(mod, mod.io)]
        plan.manager = mod.manager
        plan.cache_checks = True
        plan._checked = None
        plan.launch = object()
        plan.run()
        plan.run()
        mod.sync.assert_called_once()
        with self.subTest("shared stream"):
            other.set_stream(mod.stream)
            plan.run()
            prior = plan.device.submit_prepared.call_count
            other.stream.submit(int, "invalid")
            with self.assertRaises(ValueError):
                plan.run()
            self.assertEqual(plan.device.submit_prepared.call_count, prior)
            plan.run()
            self.assertEqual(mod.sync.call_count, 4)
            mod.stream.executor.shutdown()
        mod.manager.workspace = object()
        with self.assertRaises(ValueError):
            plan.run()
        mod.manager.workspace = plan.workspace
        mod.io = None
        with self.assertRaises(ValueError):
            plan.run()
        mod.io = plan.bindings[0][1]
        plan.run()
        mod.manager = SimpleNamespace(workspace=plan.workspace)
        with self.assertRaises(ValueError):
            plan.run()

    def test_rebinding(self):
        plan = xl.Linked.__new__(xl.Linked)
        plan.device = Mock()
        mod = SimpleNamespace(
            sync=Mock(), io=object(), manager=SimpleNamespace(workspace=None)
        )
        plan.manager = mod.manager
        plan.cache_checks = True
        plan._checked = None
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
