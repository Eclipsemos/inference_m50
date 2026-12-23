"""Projection reconstruction with four columns per iteration."""

import unittest
from conversion.qwen35_wide import _rewrite, join, tile
from conversion.qwen35_te import reduce_join, reduce_tile
from conversion.graph import _layout
from conversion.xh2_link import link, _section
from inference.xh2_isa import decode


class WideTests(unittest.TestCase):
    def test_activation_stripes(self):
        from conversion.qwen35_te import pack
        from conversion.qwen35_wide import upgrade
        from conversion.block import Step
        from conversion.graph import Program

        for k, start in ((1024, 0), (2048, 1024), (3584, 3072)):
            for chunk in (1, 4, 8, 16):
                opts = dict(chunk=chunk, row=chunk - 1, sparse_write=True)
                new = pack(k, start, wide=True, **opts)
                old = pack(k, start, **opts)
                self.assertEqual(_layout(old), _layout(new))
                ops = list(map(decode, map(int, _section(new)[1])))
                self.assertEqual(sum(s.op == "sd" for s in ops), 4)
                self.assertTrue(link([new, new]))
                if chunk == 1:
                    p = Program([Step(old, ("x",), (f"out.a{start}",))], {}, (), {}, {})
                    self.assertEqual(upgrade({0: p})[0].steps[0].data, new)
                    self.assertEqual(
                        upgrade({0: p}, wide_pack=False)[0].steps[0].data, old
                    )
        for opts in (dict(sparse_write=True), dict(chunk=1)):
            with self.assertRaises(ValueError):
                pack(1024, 0, wide=True, **opts)

    def test_group_down_packs(self):
        from dataclasses import replace
        from conversion.qwen35_te import pack, pack_down
        from conversion.qwen35_wide import group_down_packs
        from conversion.qwen35_prefill import expand
        from conversion.block import Step, PADDED_PORTS
        from conversion.graph import Program, plan

        steps = [
            Step(
                pack(3584, i, chunk=1, sparse_write=True, wide=True),
                ("ff",),
                (f"down.a{i}",),
            )
            for i in range(0, 3584, 1024)
        ]
        dst = tuple(s.outputs[0] for s in steps)
        p = Program(steps, {}, dst, plan(steps, {}, dst, separate_tiles=True), {})
        fused = group_down_packs({0: p})[0]
        self.assertEqual(fused.steps, [Step(pack_down(), ("ff",), dst)])
        self.assertEqual(fused.plan["slots"], p.plan["slots"])
        self.assertEqual(len(fused.plan["slots"]), 4)
        self.assertTrue(fused.plan["separate_tiles"])
        self.assertEqual({k for k, _ in _layout(pack_down())[1]}, PADDED_PORTS)
        self.assertTrue(link([pack_down(), pack_down()]))
        for chunk in (4, 8, 16):
            seq = expand(fused.steps, chunk)
            for row in range(chunk):
                self.assertEqual(next(seq)[2], pack_down(row=row, chunk=chunk))
        for other in [
            steps[:-1],
            steps[::-1],
            [*steps[:3], replace(steps[3], inputs=("other",))],
            fused.steps,
        ]:
            different = replace(p, steps=other)
            self.assertIs(group_down_packs({0: different})[0], different)
        with self.assertRaises(ValueError):
            pack_down(row=1, chunk=1)

    def test_wide_io(self):
        from conversion.qwen35_kernels import lookup, partial_rope, split_gate
        from conversion.qwen35_wide import upgrade_linear
        from conversion.qwen35 import VOCAB
        from conversion.block import Step
        from conversion.graph import Program

        def images(wide):
            return [
                lookup(VOCAB, 1024, wide=wide),
                split_gate(threaded=True, wide=wide),
                partial_rope(8, threaded=True, wide=wide),
                partial_rope(2, threaded=True, wide=wide),
            ]

        keep = [lookup(64, 1024), split_gate(), partial_rope(8)]
        p = Program([Step(b, (), ()) for b in images(False) + keep], {}, (), {}, {})
        self.assertEqual(p.steps, upgrade_linear({0: p}, wide_io=False)[0].steps)
        dst = upgrade_linear({0: p})[0]
        self.assertEqual([s.data for s in dst.steps], images(True) + keep)
        self.assertEqual(dst.steps, upgrade_linear({0: dst})[0].steps)
        self.assertTrue(link(images(True)))
        with self.assertRaises(ValueError):
            lookup(64, 1000, wide=True)
        with self.assertRaises(ValueError):
            split_gate(wide=True)

    def test_linear_attention(self):
        from conversion.qwen35_kernels import causal_conv, projection
        from conversion.qwen35_wide import upgrade_linear, narrow_ab, wide_conv
        from conversion.block import Step
        from conversion.graph import Program

        src = [projection(1024, 32), projection(2048, 32), causal_conv(silu=True)]
        untouched = [projection(1024, 64), causal_conv()]
        p = Program([Step(b, (), ()) for b in src + untouched], {}, (), {}, {})
        dst = upgrade_linear({0: p})[0]
        expected = [narrow_ab(1024), narrow_ab(2048), wide_conv(), *untouched]
        self.assertEqual([s.data for s in dst.steps], expected)
        self.assertEqual(
            [_layout(s.data) for s in dst.steps], [_layout(s.data) for s in p.steps]
        )
        self.assertEqual(dst.steps, upgrade_linear({0: dst})[0].steps)
        self.assertTrue(link(expected[:3]))
        paired = upgrade_linear({0: p}, paired_conv=True)[0].steps[2].data
        self.assertEqual(paired, wide_conv(paired=True))
        self.assertEqual(_layout(paired), _layout(expected[2]))
        ops = list(map(decode, map(int, _section(paired)[1])))
        self.assertEqual(sum(i.op == "sd" for i in ops), 4)
        self.assertTrue(link([paired, paired]))
        with self.assertRaises(ValueError):
            narrow_ab(2049)

    def test_interleaved_activations(self):
        from conversion.pointwise import gate4, build_pointwise
        from conversion.qwen35_kernels import causal_conv
        from conversion.qwen35_wide import upgrade_linear, conv4
        from conversion.block import Step
        from conversion.graph import Program

        ops = ("swiglu", "sigmoid_mul")
        src = [
            causal_conv(silu=True),
            *(build_pointwise(op, (1, 2048), threaded=True) for op in ops),
        ]
        expected = [conv4(), *(gate4(op) for op in ops)]
        keep = build_pointwise("swiglu", (1, 1024), threaded=True)
        p = Program([Step(b, (), ()) for b in src + [keep]], {}, (), {}, {})
        new = upgrade_linear({0: p}, interleaved=True)[0]
        self.assertEqual([s.data for s in new.steps], expected + [keep])
        self.assertEqual(new.steps, upgrade_linear({0: new}, interleaved=True)[0].steps)
        self.assertTrue(link(expected))
        self.assertEqual([_layout(b) for b in src], [_layout(b) for b in expected])
        with self.assertRaises(ValueError):
            gate4("add")

    def test_residual_pair_loads(self):
        for count, combined in ((2, False), (4, False), (1, True), (2, True)):
            for row, chunk in ((0, 1), (3, 4)):
                data = tile(
                    1024,
                    count,
                    residual=True,
                    sums=True,
                    combine=combined,
                    row=row,
                    chunk=chunk,
                )
                ops = [decode(int(w)) for w in _section(data)[1]]
                loads = [
                    (op.rd, op.imm)
                    for op in ops
                    if op.op == "ld" and op.rs1 == 10 + count
                ]
                self.assertEqual(loads, [] if combined else [(23, 0), (24, 8)])
                scalar_reads = [
                    op.imm >> 20
                    for op in ops
                    if op.op == "fp_memory_raw"
                    and op.imm & 127 == 7
                    and op.imm >> 15 & 31 == 10 + count
                ]
                self.assertEqual(scalar_reads, [0, 4, 8, 12] if combined else [])

    def test_projection_variants(self):
        for n, count, residual in [(128, 1, False), (1024, 2, True), (2048, 6, True)]:
            old = reduce_tile(n, count, chunk=1, residual=residual)
            new = tile(n, count, residual=residual)
            self.assertEqual(_rewrite(old), new)
            self.assertEqual(_layout(old), _layout(new))
            self.assertEqual(_rewrite(new), new)
            ops = list(map(decode, map(int, _section(new)[1])))
            self.assertEqual(sum(i.op == "ld" and i.rs1 == 20 for i in ops), 4 * count)
            self.assertEqual(sum(i.op == "sd" for i in ops), 2)
            self.assertTrue(link([new, new]))

    def test_prefill(self):
        for sizes in [(2048,) * 8, (2048, 1536)]:
            self.assertEqual(_rewrite(reduce_join(sizes, chunk=1)), join(sizes))
            for chunk in (1, 4, 8, 16):
                params = dict(row=chunk - 1, chunk=chunk)
                self.assertEqual(
                    _layout(join(sizes, **params)),
                    _layout(reduce_join(sizes, **params)),
                )
                self.assertEqual(
                    _layout(tile(1024, 4, **params)),
                    _layout(reduce_tile(1024, 4, **params)),
                )

    def test_preserve_unknown(self):
        for old in [
            reduce_join((32, 128), chunk=1),
            reduce_tile(32, 1, chunk=1),
            reduce_tile(1024, 1),
        ]:
            self.assertEqual(_rewrite(old), old)
        for build in [
            lambda: tile(32, 1),
            lambda: tile(128, 5),
            lambda: join((256, 32)),
            lambda: join((128,), row=4, chunk=4),
        ]:
            with self.assertRaises(ValueError):
                build()
